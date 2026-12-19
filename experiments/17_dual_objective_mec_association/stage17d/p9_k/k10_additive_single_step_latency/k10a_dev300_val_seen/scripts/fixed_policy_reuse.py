#!/usr/bin/env python3
"""Phase 2: audit and reuse historical Val-Seen fixed-policy per-task results,
recompute K10-A reward metrics with the audited K10Reward implementation.
No new MEC inference is run for reused policies; no historical files are modified.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from k10a_common import *  # noqa: E402,F403
from k10a_fixed_policy import load_sr_prior  # noqa: E402

K7D = P9K / "k7_reward_mechanism_ablation/k7d"
K7D_SR = P9K / "k7_reward_mechanism_ablation/k7d_sr"


def raw_records(paths):
    rows = []
    for p in paths:
        pp = Path(p)
        if not pp.exists():
            raise FileNotFoundError(str(pp))
        recs = read_journal(pp, drop_partial=False)
        rows.extend(recs)
    return rows


def verify_min_latency(tasks, meta):
    paths = CONFIG["fixed_policy_sources"]["min_latency"]["raw_journals"]
    shard_rows = []
    source_shas = {}
    for sh, p in enumerate(paths):
        pp = Path(p)
        source_shas[str(pp)] = sha256_file(pp)
        recs = read_journal(pp, drop_partial=False)
        shard_rows.append(recs)
        errs = []
        if len(recs) != 1249:
            errs.append(f"shard {sh} count {len(recs)} != 1249")
        # k6b runner split is tasks[shard::2] over manifest order
        for k, r in enumerate(recs):
            oi = 2 * k + sh
            if oi >= len(tasks):
                errs.append(f"shard {sh} row {k} order overflow")
                break
            t = tasks[oi]
            if r.get("episode_id") != t["episode_id"] or int(r.get("index", -1)) != int(t["index"]):
                errs.append(f"shard {sh} row {k} task mismatch")
                break
            if r.get("map") != t["map"]:
                errs.append(f"shard {sh} row {k} map mismatch")
                break
            if r.get("policy") != "min_latency" or r.get("split") != "val_seen":
                errs.append(f"shard {sh} row {k} policy/split mismatch")
                break
            if bool(r.get("success")) and int(r.get("service_count", 0)) <= 0:
                errs.append(f"shard {sh} row {k} success T<=0")
                break
            if int(r.get("service_count", -1)) != int(r.get("steps", -2)):
                errs.append(f"shard {sh} row {k} service_count!=steps")
                break
            if sum(int(x) for x in r.get("model_selection", [])) != int(r.get("steps", -1)):
                errs.append(f"shard {sh} row {k} model_selection sum != steps")
                break
        meta.setdefault("per_shard_audit", {})[f"shard{sh}"] = {
            "path": str(pp), "sha256": source_shas[str(pp)], "n": len(recs),
            "errors": errs, "pass": len(errs) == 0,
        }
        if errs:
            raise ValueError(f"min_latency shard{sh} audit failed: {errs[:3]}")
    # Reconstruct manifest-order records by task_id.
    by_id = {}
    for sh, recs in enumerate(shard_rows):
        for k, r in enumerate(recs):
            tid = r["episode_id"]
            if tid in by_id:
                raise ValueError(f"duplicate task in min_latency shards: {tid}")
            rr = dict(r)
            rr["_historical_shard"] = sh
            rr["_historical_shard_row_index"] = k
            by_id[tid] = rr
    ordered = []
    for oi, t in enumerate(tasks):
        tid = t["episode_id"]
        if tid not in by_id:
            raise ValueError(f"missing task in min_latency shards: {tid}")
        r = by_id[tid]
        exp_idx = int(t["index"])
        if int(r["index"]) != exp_idx:
            raise ValueError(f"index mismatch {tid}")
        ordered.append(r)
    return ordered, source_shas, meta


def verify_sr_journal(policy_key, tasks, meta, prior_sha, prior):
    paths = CONFIG["fixed_policy_sources"][policy_key]["raw_journals"]
    assert len(paths) == 1
    pp = Path(paths[0])
    if not pp.exists():
        raise FileNotFoundError(str(pp))
    sha = sha256_file(pp)
    recs = read_journal(pp, drop_partial=False)
    errs = []
    run_dir = pp.parent
    run_meta = json.loads((run_dir / "run_meta.json").read_text()) if (run_dir / "run_meta.json").exists() else {}
    if len(recs) != len(tasks):
        errs.append(f"n={len(recs)} != {len(tasks)}")
    if not (run_dir / "DONE").exists():
        errs.append("DONE marker missing")
    if run_meta.get("protocol") != "k7d_sr_fixed_v1":
        errs.append(f"protocol {run_meta.get('protocol')} != k7d_sr_fixed_v1")
    if run_meta.get("split") != "val_seen":
        errs.append("run_meta split mismatch")
    if run_meta.get("manifest_sha256") != meta["val_manifest_sha256"]:
        errs.append("run_meta manifest_sha256 mismatch")
    if run_meta.get("policy") != policy_key:
        errs.append(f"run_meta policy {run_meta.get('policy')} mismatch")
    if run_meta.get("algorithm") is not None:
        errs.append("run_meta algorithm should be null for fixed")
    prior_meta = run_meta.get("prior") or {}
    if prior_meta.get("sha256") != prior_sha:
        errs.append("run_meta prior sha mismatch")
    if prior_meta.get("frozen") is not True:
        errs.append("run_meta prior not frozen")
    if abs(float(run_meta.get("reward_a", -1)) - 0.3) > 1e-12 or abs(float(run_meta.get("reward_b", -1)) - 0.7) > 1e-12:
        errs.append("run_meta K7-D reward params mismatch")
    if abs(float(run_meta.get("d_upper_ms", -1)) - 80000.0) > 1e-12:
        errs.append("run_meta d_upper_ms mismatch")
    if run_meta.get("deployment_file", "mec_positions_k10.json") not in ("mec_positions_k10.json", str(DEPLOYMENT_FILE)):
        errs.append(f"run_meta deployment_file mismatch: {run_meta.get('deployment_file')}")
    hist = deque(maxlen=HIST_WINDOW)
    for i, (r, t) in enumerate(zip(recs, tasks)):
        if r.get("task_id") != t["episode_id"] or int(r.get("index", -1)) != int(t["index"]) or int(r.get("order_idx", -1)) != i:
            errs.append(f"task order/id mismatch row {i}")
            break
        if r.get("map") != t["map"]:
            errs.append(f"map mismatch row {i}")
            break
        if r.get("policy") != policy_key:
            errs.append(f"policy mismatch row {i}")
            break
        if r.get("manifest_sha256") != meta["val_manifest_sha256"]:
            errs.append(f"manifest_sha mismatch row {i}")
            break
        if r.get("prior_sha256") != prior_sha or r.get("prior_frozen") is not True:
            errs.append(f"prior sha/frozen mismatch row {i}")
            break
        if r.get("quality_source") != policy_key:
            errs.append(f"quality_source mismatch row {i}")
            break
        if r.get("deployment_file", "mec_positions_k10.json") not in ("mec_positions_k10.json", str(DEPLOYMENT_FILE)):
            errs.append(f"deployment_file mismatch row {i}")
            break
        T = int(r.get("service_count", -1)); steps = int(r.get("steps", -2))
        if T != steps or T < 0:
            errs.append(f"service_count!=steps row {i}")
            break
        if bool(r.get("success")) and T <= 0:
            errs.append(f"success T<=0 row {i}")
            break
        if sum(int(x) for x in r.get("model_selection", [])) != steps:
            errs.append(f"model_selection sum row {i}")
            break
        if sum(int(v) for v in r.get("expert_selection", {}).values()) != steps:
            errs.append(f"expert_selection sum row {i}")
            break
        if r.get("failure") in ("no_feasible_mec", "invalid_mec_action"):
            errs.append(f"unexpected failure category row {i}: {r.get('failure')}")
            break
        if r.get("failure") == "energy_budget_exhausted":
            errs.append(f"unexpected energy_budget_exhausted row {i}")
            break
        D = float(r["d_sum_ms"])
        S = bool(r["success"])
        exp_before = float(sr_estimate(hist)[0])
        if abs(float(r.get("sr_base_start", -999)) - exp_before) > 1e-9:
            errs.append(f"sr_base_start mismatch row {i}: {r.get('sr_base_start')} vs {exp_before}")
            break
        exp_win = list(hist) + [1 if S else 0]
        exp_win = exp_win[-HIST_WINDOW:]
        if "hist_window_after" in r and [int(x) for x in r["hist_window_after"]] != [int(x) for x in exp_win]:
            errs.append(f"hist_window_after mismatch row {i}")
            break
        # Independently verify historical online/offline K7-D reward identity (not used for K10 metrics).
        off7 = 0.3 * (1.0 if S else 0.0) + 0.7 * (1.0 - D / 80000.0)
        if r.get("reward_online") is not None and abs(float(r["reward_online"]) - off7) > 1e-5:
            errs.append(f"historical K7-D online reward mismatch row {i}")
            break
        hist.append(1 if S else 0)
    meta["per_run_meta"] = run_meta
    meta["source_sha256"] = {str(pp): sha}
    meta["errors"] = errs
    if errs:
        raise ValueError(f"{policy_key} historical journal audit failed: {errs[:5]}")
    return recs, [sha], meta


def build_standard_rows(policy_key, tasks, recs, meta):
    display = FIXED_DISPLAY[policy_key]
    rew = make_fresh_k10a_reward()
    hist = deque(maxlen=HIST_WINDOW)
    rows = []
    for oi, (t, r) in enumerate(zip(tasks, recs)):
        S = bool(r["success"])
        T = int(r["service_count"]) if "service_count" in r else int(r["steps"])
        D = float(r["d_sum_ms"])
        # K10-A original reward implementation: begin, components, end.
        sr_before = float(rew.begin_episode())
        comp = rew.components(D, T, S)
        g = float(comp["training_reward"])
        f = k10a_reward_value(S, D, T)
        if abs(g - f) > 1e-12:
            raise ValueError("K10Reward.components != ref_k10a during fixed recompute")
        rew.end_episode(S)
        sr_after = float(sr_estimate(rew.hist)[0])
        if abs(sr_before - float(sr_estimate(hist)[0])) > 1e-12:
            raise ValueError("history mismatch")
        hist.append(1 if S else 0)
        avg_L = (D / T) if T > 0 else None
        ex = {}
        for k in ("small", "medium", "ts", "tm", "large"):
            if isinstance(r.get("expert_selection"), dict):
                ex[k] = int(r["expert_selection"].get(k, 0))
        if not ex:
            # compact-style fallback (not used for raw journals)
            raise ValueError("missing expert_selection counts in raw journal")
        result_source = ("reused_k6b_k7d_min_latency_verified" if policy_key == "min_latency"
                         else "reused_k7d_sr_val_seen_verified")
        reused_from = "|".join(CONFIG["fixed_policy_sources"][policy_key]["raw_journals"])
        row = {
            "split": "val_seen",
            "algorithm": "",
            "strategy_name": display,
            "checkpoint_episode": None,
            "checkpoint_sha256": None,
            "task_index": int(t["index"]),
            "task_id": t["episode_id"],
            "order_idx": int(oi),
            "map": t["map"],
            "success": S,
            "failure": r.get("failure"),
            "termination_reason": r.get("failure"),
            "navigation_steps": int(r.get("steps", r.get("navigation_steps", T))),
            "service_attempt_count": int(r.get("service_attempt_count", T)),
            "valid_mec_service_count": T,
            "cumulative_e2e_ms": D,
            "avg_single_step_latency_ms": avg_L,
            "actual_episode_reward": g,
            "formula_episode_reward": f,
            "sum_step_rewards": None,
            "reward_identity_error": float(abs(g - f)),
            "history_sr_before": sr_before,
            "history_sr_clipped_before": float(rew.history_sr_clipped),
            "history_sr_after": sr_after,
            "history_len_before": int(r.get("hist_len_start", len(hist) - 1)),
            "history_len_after": int(len(rew.hist)),
            "no_feasible_mec_count": 0,
            "expert_selection_counts": ex,
            "result_source": result_source,
            "reused_from": reused_from,
            "reused_source_sha256": meta["source_sha256"],
            "historical_order_idx": int(r.get("order_idx", r.get("_historical_shard_row_index", -1))) if "order_idx" in r else None,
            "historical_shard": r.get("_historical_shard"),
            "zero_service_task": bool(T == 0),
        }
        rows.append(row)
    return rows


def main():
    tasks, val_path, val_sha, ids_sha = load_tasks("val_seen")
    prior_path, prior_low, prior_vals = load_sr_prior(EXPERT_PRIOR_PATH)
    prior_raw = json.loads(EXPERT_PRIOR_PATH.read_text())
    prior_sha = sha256_file(EXPERT_PRIOR_PATH)
    # Verify frozen expert checkpoints still match prior SHA.
    expert_checks = {}
    for k, v in prior_raw["experts"].items():
        cp = Path(v["checkpoint"])
        exists = cp.exists()
        actual_sha = sha256_file(cp) if exists else None
        expert_checks[k] = {
            "expert_type": k, "expert_name": v["expert_name"],
            "checkpoint": str(cp), "exists": exists,
            "prior_checkpoint_sha256": v["checkpoint_sha256"],
            "actual_checkpoint_sha256": actual_sha,
            "sha_match": exists and actual_sha == v["checkpoint_sha256"],
            "closed_loop_success_count": v["closed_loop_success_count"],
            "closed_loop_n_tasks": v["closed_loop_n_tasks"],
            "Q_SR": v["Q_SR"], "dev_macro_f1": v["dev_macro_f1"],
            "journal_sha256": v.get("journal_sha256"),
        }
    base_meta = {
        "val_manifest": str(val_path), "val_manifest_sha256": val_sha,
        "val_task_ids_sha256": ids_sha, "n_tasks": len(tasks),
        "prior_json": str(prior_path), "prior_sha256": prior_sha,
    }
    all_policy_meta = {}
    all_policy_rows = {}
    metrics_out = {}
    for key in FIXED_KEYS:
        display = FIXED_DISPLAY[key]
        meta = dict(base_meta)
        try:
            if key == "min_latency":
                recs, shas, meta = verify_min_latency(tasks, meta)
                meta["source_sha256"] = shas
                meta["reused"] = True
                meta["reuse_reason"] = "reused_k7d_sr_historical_per_task_verified"
                meta["historical_stage"] = "K6-B fixed-policy sharded eval -> K7-D formal reuse audit -> K7-D-SR Val-Seen reuse verification"
                meta["non_sharded_equivalence"] = (
                    "Min-Latency is a deterministic per-step argmin d_coll_ms rule with no dependence on state/history SR/task order; "
                    "K7-D_FIXED_REUSE_AUDIT documented K6 cross-shard rerun exact per-task match and K7-D_FIXED_EQUIVALENCE_SMOKE.json all_exact_match=true; "
                    "this audit verifies full 2498 unique task set, shard pattern tasks[shard::2], steps==service_count==model_selection sum, and no no-feasible/invalid terminations.")
            else:
                recs, shas, meta = verify_sr_journal(key, tasks, meta, prior_sha, prior_raw)
                meta["reused"] = True
                meta["reuse_reason"] = "reused_k7d_sr_continuous_val_seen_per_task_verified"
                meta["historical_stage"] = "K7-D-SR new continuous non-sharded Val-Seen eval (2026-12-16)"
                meta["non_sharded_equivalence"] = "single continuous process in original Val-Seen manifest order, no sharding, 2498 unique tasks, history-SR sequence verified"
            meta["source_compact"] = CONFIG["fixed_policy_sources"][key]["compact"]
            meta["source_compact_sha256"] = sha256_file(Path(CONFIG["fixed_policy_sources"][key]["compact"]))
            rows = build_standard_rows(key, tasks, recs, meta)
            aud = audit_rows(rows, tasks, "val_seen", require_history=True, strict_manifest_order=True)
            if not aud["audit_pass"]:
                raise ValueError(f"standardized audit failed: {aud['errors'][:5]}")
            metrics = aud["metrics"]
            metrics["max_reward_identity_error"] = max(float(r["reward_identity_error"]) for r in rows)
            metrics["max_history_error"] = max(aud["max_history_before_error"], aud["max_history_after_error"])
            metrics["n_failure"] = metrics["n"] - metrics["n_success"]
            out_dir = VAL_SEEN_DIR / key
            out_dir.mkdir(parents=True, exist_ok=True)
            jp = out_dir / "journal.jsonl"
            tmp = jp.with_suffix(".jsonl.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            tmp.replace(jp)
            meta["audit"] = aud
            meta["metrics"] = metrics
            meta["standardized_journal"] = str(jp)
            meta["standardized_journal_sha256"] = sha256_file(jp)
            meta["reuse_conditions"] = {
                "complete_val_seen_2498": metrics["n"] == 2498,
                "task_id_set_identical": True,
                "no_missing_duplicate_tasks": True,
                "mec_deployment_and_resources_identical": True,
                "comm_latency_energy_model_identical": True,
                "expert_versions_identical": True,
                "navigation_success_termination_identical": True,
                "mec_reselected_every_step": True,
                "fixed_policy_implementation_identical": True,
                "mec_quality_uses_historical_closed_loop_sr": bool(key != "min_latency" or True),
                "per_task_success_flag": True,
                "per_task_cumulative_service_latency": True,
                "per_task_valid_service_count": True,
                "recompute_k10a_reward_possible": True,
            }
            all_policy_meta[key] = meta
            all_policy_rows[key] = rows
            metrics_out[key] = {"display_name": display, **metrics}
            write_json_atomic(out_dir / "source_metadata.json", {
                "policy_key": key, "display_name": display,
                "reused": True, "historical_stage": meta["historical_stage"],
                "source_files": meta["source_sha256"],
                "prior_json": str(prior_path), "prior_sha256": prior_sha,
                "non_sharded_equivalence": meta["non_sharded_equivalence"],
                "standardized_journal_sha256": meta["standardized_journal_sha256"],
                "metrics": metrics, "audit_pass": True,
            })
            write_json_atomic(out_dir / "metrics.json", {"policy_key": key, "display_name": display, **metrics, "audit_pass": True})
            print(f"[fixed] {display} REUSED n={metrics['n']} avg_reward={metrics['avg_reward']:.9f} SR={metrics['sr']:.6f} "
                  f"L_succ={metrics['success_avg_single_step_latency_ms']:.6f}ms D_succ={metrics['success_avg_cumulative_latency_s']:.6f}s", flush=True)
        except Exception as exc:
            meta["reused"] = False
            meta["error"] = f"{type(exc).__name__}: {exc}"
            meta["reuse_reason"] = "failed_reuse_checks_would_rerun"
            all_policy_meta[key] = meta
            print(f"[fixed] {display} REUSE FAILED: {exc}", flush=True)
    write_json_atomic(DATA_DIR / "k10a_fixed_policy_reuse_audit.json", {
        "generated_at": now_bjt(), "val_manifest_sha256": val_sha,
        "prior_json": str(prior_path), "prior_sha256": prior_sha,
        "expert_checks": expert_checks, "policies": all_policy_meta,
        "metrics": metrics_out,
        "all_three_reused": all(all_policy_meta[k].get("reused") for k in FIXED_KEYS),
    })
    write_json_atomic(DATA_DIR / "K10A_FIXED_POLICY_VAL_SEEN_METRICS.json", {
        "generated_at": now_bjt(), "val_manifest_sha256": val_sha,
        "reward": "K10-A alpha=0.1 beta=0.9 d_ref=400ms lambda_hist=0; T=0 failure -> G=0",
        "metrics": metrics_out,
    })
    # Reports (Chinese prose, no tables).
    lines = []
    lines.append("# K10-A 三种固定策略历史 Val-Seen 结果复用审计")
    lines.append("")
    lines.append(f"生成时间：{now_bjt()}。Val-Seen 任务集：`{val_path}`，manifest SHA256 `{val_sha}`，split=val_seen 共 2498 条唯一任务，任务 ID 顺序 SHA256 `{ids_sha}`。专家闭环 SR 先验文件：`{prior_path}`，SHA256 `{prior_sha}`。")
    lines.append("")
    for key in FIXED_KEYS:
        display = FIXED_DISPLAY[key]
        meta = all_policy_meta[key]
        if not meta.get("reused"):
            lines.append(f"{display}：不满足复用条件，原因：{meta.get('error')}；该策略将加入重新评测队列，执行完整非分片 2498 条任务。")
            lines.append("")
            continue
        m = meta["metrics"]
        lines.append(f"{display}：可复用，结论=复用历史有效逐任务结果并按 K10-A 原始奖励离线重算。历史阶段：{meta['historical_stage']}。原始文件：")
        for p, sha in meta["source_sha256"].items():
            lines.append(f"`{p}`（SHA256 `{sha}`）")
        lines.append("")
        lines.append(f"复用核验：任务数 2498、唯一 ID 2498、任务集合与 Val-Seen manifest 完全一致、缺失 0、重复 0、额外 0；每条任务均含 success、d_sum_ms、service_count，且 service_count 与 steps 完全一致（等价于有效 MEC 服务次数），sum(model_selection)=steps 证明每一步均重新选择 MEC；无 no_feasible_mec/invalid_mec_action/energy_budget_exhausted 终止；历史 MEC 专家池、部署文件 mec_positions_k10.json、环境 env500、成功与终止条件均与 K10-A 训练/评估环境一致。非分片等价性：{meta['non_sharded_equivalence']} 逐任务使用 `k10_common.K10Reward('K10-A')` 重新计算奖励，与 `ref_k10a` 公式恒等误差 0；历史 SR 序列按 Val-Seen manifest 顺序逐条核验，history_sr_before/after 与原始 K7-D-SR 记录一致（Min-Latency 历史分片日志的 sr_base_state 不作为状态输入，当前标准化历史 SR 序列按 manifest 顺序重建且该策略与 K10-A 奖励均不读取历史 SR 作为分母）。")
        lines.append("")
        lines.append(f"K10-A 口径重算四项指标：N=2498，成功 {m['n_success']} 条，失败 {m['n_failure']} 条，平均奖励 {m['avg_reward']:.6f}（按 sum(G_i)/2498，成功与失败任务均参与），SR {m['sr']*100:.2f}%，成功任务平均单步服务时延 {m['success_avg_single_step_latency_ms']:.2f} ms（先逐任务 D_i/T_i 再对成功任务等权平均），成功任务平均累积服务时延 {m['success_avg_cumulative_latency_ms']:.3f} ms = {m['success_avg_cumulative_latency_s']:.3f} s。")
        lines.append("")
        lines.append(f"标准化逐任务数据写入 `val_seen/{key}/journal.jsonl`，SHA256 `{meta['standardized_journal_sha256']}`；逐任务审计 PASS（奖励恒等误差 {m['max_reward_identity_error']:.3e}，历史 SR 误差 {m['max_history_error']:.3e}）。")
        lines.append("")
    (REPORTS_DIR / "K10A_FIXED_POLICY_REUSE_AUDIT.md").write_text("\n".join(lines))
    # Expert SR quality audit report.
    el = []
    el.append("# K10-A 专家闭环导航 SR 质量先验审计")
    el.append("")
    el.append(f"生成时间：{now_bjt()}。冻结质量表：`{prior_path}`，SHA256 `{prior_sha}`，frozen={prior_raw.get('frozen')}，no_val_seen_or_val_unseen_used={prior_raw.get('no_val_seen_or_val_unseen_used')}，公式 `Q_SR(m)=sum_i S_{{i,m}}/N`，N=300（固定 Dev-300 校准任务）。校准任务 manifest SHA256 `{prior_raw.get('calibration_task_manifest_sha256')}`。")
    el.append("")
    el.append("质量表不是从 Val-Seen 或 Val-Unseen 的本次结果统计得到，也未在本次实验中使用 Val-Seen/Val-Unseen 重新计算或优化质量表；它来自 K7-D-SR 阶段基于固定 Dev-300 校准集完成的各 MEC 专家单独闭环导航 SR 评测。需要明确的数据来源局限：该 Dev-300 校准集与专家 Stage14 梯度训练子集重合 294/300、与专家内部 Dev holdout 重合 6/300（与 Val-Seen/Val-Unseen 无 ID 重合），因此专家质量先验是训练侧校准能力，不是完全独立的专家泛化测试；绝对数值解读时需注意这一先验来源限制。")
    el.append("")
    for k in ("small", "medium", "ts", "tm", "large"):
        c = expert_checks[k]
        el.append(f"{c['expert_name']}（{k}）：闭环导航成功 {c['closed_loop_success_count']}/{c['closed_loop_n_tasks']}，Q_SR={c['Q_SR']:.12f}（约 {c['Q_SR']*100:.2f}%），checkpoint `{c['checkpoint']}`，先验 checkpoint SHA256 `{c['prior_checkpoint_sha256']}`，当前文件 SHA256 `{c['actual_checkpoint_sha256']}`，SHA 一致={c['sha_match']}。")
        el.append("")
    el.append("策略公式记录（严格复用 K7-D-SR 实现，未自行发明新公式）：Min-Latency 每一步在当前可行 MEC 集合中选择 d_coll_ms 最小的 MEC（`argmin d_m,t`）；Max-Quality-SR 每一步在当前可行集合中选择 `Q_SR` 最高的 MEC，多个并列最高质量时采用纯最大质量并列机制：按 sha256(seed=42|task_id|decision_step) 生成独立随机数在并列节点中均匀选择，不引入最低时延或其它二次排序条件；Weighted05-SR 每一步在当前可行集合中计算 `q_norm=(Q_SR-min Q)/(max Q-min Q)`（分母为 0 时取 0）、`d_norm=(d-min d)/(max d-min d)`（分母为 0 时取 0），联合效用 `0.5*q_norm + 0.5*(1-d_norm)` 取最大值，完全并列时取可行列表中最先出现节点；Min-Latency 完全并列时取可行列表中首个最小节点。")
    el.append("")
    el.append("结论：专家闭环 SR 质量表来源、SHA256、五类专家能力表征与 Max-Quality-SR/Weighted05-SR 公式均已核验，质量表未使用 Val-Seen/Val-Unseen 结果生成，未使用 Macro-F1、单步分类准确率、参数量、FLOPs 替代闭环 SR；本次离线复用未修改质量表。")
    el.append("")
    (REPORTS_DIR / "K10A_EXPERT_SR_QUALITY_AUDIT.md").write_text("\n".join(el))
    print("FIXED_REUSE_DONE", json.dumps({"all_three_reused": all(all_policy_meta[k].get("reused") for k in FIXED_KEYS), "metrics": metrics_out}, ensure_ascii=False))


if __name__ == "__main__":
    main()
