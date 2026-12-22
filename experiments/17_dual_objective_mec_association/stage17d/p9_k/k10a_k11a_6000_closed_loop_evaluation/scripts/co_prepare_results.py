#!/usr/bin/env python3
"""Idempotent result validation, per-task canonical data export, stage
manifests and READY markers for staged GitHub commits (stages 2-5)."""
from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

from co_common import *  # noqa: F401,F403
import co_state as st

ROOT = Path(CONFIG["experiment_dir"])
DATA = ROOT / "data"
LOGS = ROOT / "logs"
PREP = DATA / "prepared"
PREP.mkdir(parents=True, exist_ok=True)
READY = ROOT / "final_status"
READY.mkdir(parents=True, exist_ok=True)


def _atomic_write(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(p)


def _val_tasks():
    return load_tasks("val_seen")


def _dev_tasks():
    return load_tasks("dev300")


def _norm_row(raw, experiment, strat, display, ep, ck_path, ck_sha, is_fixed,
              source_path, source_sha, experiment_group=None):
    S = bool(raw.get("success"))
    T = int(raw.get("valid_mec_service_count", raw.get("valid_service_steps", 0)))
    D = float(raw.get("cumulative_e2e_ms", raw.get("cumulative_e2e_latency_ms", 0.0)))
    R = float(raw.get("actual_episode_reward", raw.get("original_reward", 0.0)))
    L = (D / T) if T > 0 else None
    selected_mec = raw.get("selected_mec_counts", None)
    if selected_mec is None:
        sm_out = "UNAVAILABLE"
        sm_avail = False
    else:
        sm_out = json.dumps(selected_mec, ensure_ascii=False, sort_keys=True) if isinstance(selected_mec, dict) else str(selected_mec)
        sm_avail = True
    experts = raw.get("selected_expert_counts", raw.get("expert_selection_counts", None))
    if experts is None:
        ex_out = "UNAVAILABLE"
    else:
        ex_out = json.dumps(experts, ensure_ascii=False, sort_keys=True) if isinstance(experts, dict) else str(experts)
    out = {
        "experiment": ("SHARED" if is_fixed else experiment),
        "experiment_group": (experiment_group or ("SHARED" if is_fixed else experiment)),
        "algorithm": display,
        "algorithm_key": strat,
        "strategy_key": strat,
        "checkpoint_episode": (None if is_fixed else int(ep)),
        "checkpoint_path": ("" if is_fixed else str(ck_path)),
        "checkpoint_sha256": (None if is_fixed else ck_sha),
        "task_index": int(raw.get("task_index", -1)),
        "order_idx": int(raw.get("order_idx", raw.get("task_index", -1))),
        "task_id": str(raw.get("task_id")),
        "map_id": str(raw.get("map", raw.get("map_id"))),
        "success": int(S),
        "terminal_reason": str(raw.get("terminal_reason", raw.get("termination_reason", raw.get("failure", "")))),
        "decision_steps": int(raw.get("navigation_steps", raw.get("decision_steps", -1))),
        "valid_service_steps": int(T),
        "cumulative_e2e_latency_ms": D,
        "avg_single_step_latency_ms": (None if L is None else L),
        "original_reward": R,
        "formula_episode_reward": (float(raw["formula_episode_reward"]) if raw.get("formula_episode_reward") is not None else R),
        "swse_contribution": (R if S else 0.0),
        "lcsr_120_contribution": (1.0 if (S and L is not None and L <= 120.0) else 0.0),
        "selected_mec_counts": sm_out,
        "selected_mec_counts_available": bool(sm_avail),
        "selected_expert_counts": ex_out,
        "no_feasible_mec_count": int(raw.get("no_feasible_mec_count", 0)),
        "history_sr_before": raw.get("history_sr_before"),
        "history_sr_after": raw.get("history_sr_after"),
        "reward_identity_error": float(raw.get("reward_identity_error", abs(R - k10a_reward_value(S, D, T)))),
        "zero_service_task": bool(T == 0),
        "result_source": raw.get("result_source", ""),
        "reused_from": raw.get("reused_from"),
        "source_journal_path": str(source_path),
        "source_journal_sha256": source_sha,
    }
    return out


def _write_canonical_dataset(out_dir, rows, required_cols=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "journal.jsonl"
    tmp = jp.with_name(jp.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(jp)
    cols = required_cols or (REQUIRED_TASK_COLUMNS + [
        "algorithm_key", "checkpoint_sha256", "task_index", "order_idx",
        "selected_mec_counts_available", "formula_episode_reward",
        "reward_identity_error", "history_sr_before", "history_sr_after",
        "zero_service_task", "result_source", "reused_from",
        "source_journal_path", "source_journal_sha256",
    ])
    cp = out_dir / "tasks.csv"
    tmpc = cp.with_name(cp.name + f".tmp.{os.getpid()}")
    with open(tmpc, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            rr = {k: ("" if r.get(k) is None else r.get(k)) for k in cols}
            w.writerow(rr)
    tmpc.replace(cp)
    return jp, cp


def _metrics_flat(prefix, m):
    d = {}
    keys = [
        "n", "n_success", "n_failure", "n_zero_service", "sr", "sr_pct",
        "avg_reward", "success_avg_single_step_latency_ms",
        "success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_s",
        "swse", "swse_x100", "swse_sr_times_latency_formula", "swse_formula_max_abs_diff",
        "lcsr_120", "lcsr_120_pct", "reward_success_contrib", "reward_failure_contrib",
        "reward_contrib_sum", "reward_contrib_sum_abs_diff_from_avg",
        "swse_minus_reward_success_contrib", "failure_reward_share",
        "success_conditional_avg_reward", "failure_conditional_avg_reward",
        "success_decision_steps_mean", "failure_decision_steps_mean",
        "failure_successful_service_latency_mean_ms", "n_failure_with_services",
        "failure_avg_cumulative_latency_ms_with_services",
    ] + [f"lcsr_{t}" for t in LCSR_THRESHOLDS] + [f"lcsr_{t}_pct" for t in LCSR_THRESHOLDS]
    for k in keys:
        d[prefix + k] = m.get(k)
    return d


def _load_selected():
    p = DATA / "c1_selected_checkpoints.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    return d.get("selected", d)


def _prepare_fixed():
    marker = PREP / "fixed.json"
    if marker.exists() and (ROOT / "data/fixed_policy_recomputed_metrics.csv").exists():
        return marker.exists()
    tasks, _, _, _ = _val_tasks()
    hv_p = DATA / "historical_valseen_audit.csv"
    if not hv_p.exists():
        return False
    # ensure raga_f1 complete
    raga_out = fixed_output_dir("raga_f1", "val_seen")
    if not (raga_out / "DONE").exists() or not (raga_out / "complete.json").exists():
        return False
    # wait until all 3 historical fixed audited pass
    metrics_rows = []
    metrics_json = {}
    reports = []
    for strat in FIXED:
        src_info = fixed_source(strat)
        if strat == "raga_f1":
            src_journal = raga_out / "journal.jsonl"
            reused = False
            exp_group = "SHARED"
            ck_path = ""; ck_sha = None; ep = None
        else:
            src_journal = Path(src_info["dir"]) / "journal.jsonl"
            reused = True
            exp_group = "SHARED"
            ck_path = ""; ck_sha = None; ep = None
        raw_rows = read_journal(src_journal, drop_partial=False)
        if len(raw_rows) != 2498:
            return False
        aud = audit_rows(raw_rows, tasks, "val_seen")
        if not aud["audit_pass"]:
            raise RuntimeError(f"fixed {strat} audit failed: {aud['errors'][:5]}")
        src_sha = sha256_file(src_journal)
        nr = [_norm_row(r, exp_group, strat, FIXED_DISPLAY[strat], ep, ck_path, ck_sha,
                        True, src_journal, src_sha) for r in raw_rows]
        # audit canonical rows independently too
        aud_c = audit_rows(nr, tasks, "val_seen")
        if not aud_c["audit_pass"]:
            raise RuntimeError(f"fixed canonical {strat} audit failed: {aud_c['errors'][:5]}")
        jp, cp = _write_canonical_dataset(ROOT / "fixed_policies" / strat, nr)
        m = compute_extended_metrics(nr)
        taus, curve = lcsr_full_curve(nr)
        rec = {
            "experiment": "SHARED", "strategy_key": strat, "algorithm": FIXED_DISPLAY[strat],
            "strategy_type": "fixed", "shared_across_groups": True,
            "checkpoint_episode": None, "checkpoint_path": "", "checkpoint_sha256": None,
            "source_journal_path": str(src_journal), "source_journal_sha256": src_sha,
            "reused_historical": bool(reused), "canonical_journal": str(jp), "canonical_csv": str(cp),
            "audit_pass": True, "max_actual_formula_error": aud["max_actual_formula_error"],
            "max_history_before_error": aud["max_history_before_error"],
            "max_history_after_error": aud["max_history_after_error"],
            **m,
        }
        metrics_json[strat] = rec
        row = {k: v for k, v in rec.items() if k != "lcsr_curve_counts"}
        row.update({f"lcsr_{t}": m.get(f"lcsr_{t}") for t in LCSR_THRESHOLDS})
        row["lcsr_full_curve_source"] = str(ROOT / "plots" / "source" / "fig3_lcsr_curves.csv")
        metrics_rows.append(row)
        reports.append((strat, rec))
        _atomic_write(PREP / f"fixed_{strat}.json", json.dumps(rec, ensure_ascii=False, indent=2) + "\n")
    # Save fixed metrics CSV/JSON
    cols = []
    for r in metrics_rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    csv_p = DATA / "fixed_policy_recomputed_metrics.csv"
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in metrics_rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    _atomic_write(DATA / "fixed_policy_recomputed_metrics.json",
                  json.dumps({"schema": "fixed_policy_recomputed_metrics_v1", "generated_at": now_bjt(),
                              "source": "Raw per-task journals recomputed with unified extended metrics; not historical rounded means",
                              "strategies": metrics_json}, ensure_ascii=False, indent=2) + "\n")
    # report
    lines = ["# FIXED_POLICIES_REPORT — 固定策略与 RAGA-F1 重算指标", "",
             "生成时间：%s" % now_bjt(), "",
             "所有数值由原始逐任务日志重新计算（全部分母为 N=2498，不采用历史取整均值）；固定策略在 K10-A/K11-A 共享同一环境/任务。", "",
             "| 策略 | 来源 | Avg Original Reward | SR | N_succ/N_fail | L_succ (ms) | C_succ (ms) | SWSE | SWSE×100 | LCSR@120% | 失败奖励占比 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for strat, rec in reports:
        lines.append(f"| {FIXED_DISPLAY[strat]} | {'历史复用（审计通过）' if rec['reused_historical'] else '新跑完整2498'} | "
                     f"{rec['avg_reward']:.6f} | {rec['sr']*100:.4f}% | {rec['n_success']}/{rec['n_failure']} | "
                     f"{rec['success_avg_single_step_latency_ms']:.4f} | {rec['success_avg_cumulative_latency_ms']:.4f} | "
                     f"{rec['swse']:.6f} | {rec['swse_x100']:.4f} | {rec['lcsr_120_pct']:.4f}% | "
                     f"{(rec['failure_reward_share']*100 if rec['failure_reward_share'] is not None else 0):.4f}% |")
    lines += ["", "## 规则与来源", "",
              "- Min-Latency：原始 K7-D-SR 去重审计固定策略，argmin 可行 d_coll_ms，可行集内逐步选择；历史 K6-B 分片→K7-D 等价复评记录见历史 source_metadata。",
              "- Max-Quality-SR：argmax 原始 Q_SR，等质量纯 sha256(seed|task_id|decision_step) 均匀随机并列，无额外时延 tie-break（修正后版本）；历史 Val-Seen 完整2498复用。",
              "- RAGA-SR：`U=0.1*Q_SR+0.9*(1-d_coll_ms/400)`，raw d_coll_ms，固定400分母，无 min-max，argmax 首个可行并列；历史 Val-Seen 完整2498复用。",
              "- RAGA-F1：与 RAGA-SR 完全相同公式/分母/并列规则，仅 Q 向量替换为原始 `Q_F1=dev_macro_f1`（small=0.6132454103678778, medium=0.5994739901581578, ts=0.6459113914100157, tm=0.6421292805855306, large=0.6394591636780703），新跑完整2498连续任务。",
              "- 质量来源与泄露风险详见 `QUALITY_PROVENANCE.md`；历史固定 journal 缺少 `selected_mec_counts` 的字段在统一 CSV 中显式标记 UNAVAILABLE，不伪造。", ""]
    _atomic_write(ROOT / "reports/FIXED_POLICIES_REPORT.md", "\n".join(lines) + "\n")
    # manifest
    mf_files = []
    for bp in [ROOT / "fixed_policies", DATA / "fixed_policy_recomputed_metrics.csv",
               DATA / "fixed_policy_recomputed_metrics.json", ROOT / "reports/FIXED_POLICIES_REPORT.md"]:
        if bp.is_dir():
            for q in sorted(bp.rglob("*")):
                if q.is_file():
                    mf_files.append({"path": str(q.relative_to(ROOT)), "bytes": q.stat().st_size, "sha256": sha256_file(q)})
        elif bp.exists():
            mf_files.append({"path": str(bp.relative_to(ROOT)), "bytes": bp.stat().st_size, "sha256": sha256_file(bp)})
    manifest = {
        "stage": 3, "generated_at": now_bjt(),
        "files": mf_files,
        "metrics_file_sha256": sha256_file(DATA / "fixed_policy_recomputed_metrics.csv"),
    }
    _atomic_write(ROOT / "manifests/STAGE3_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    _atomic_write(READY / "STAGE3_READY", now_bjt() + "\n")
    _atomic_write(marker, json.dumps({"prepared_at": now_bjt()}, indent=2) + "\n")
    return True


def _prepare_val_strategy(exp, strat):
    marker = PREP / f"val_{exp}_{strat}.json"
    if marker.exists():
        try:
            rec = json.loads(marker.read_text())
            if rec.get("audit_pass"):
                return rec
        except Exception:
            pass
    sel = _load_selected()
    rec_sel = (sel.get(exp) or {}).get(strat)
    if not rec_sel:
        return None
    tasks, _, _, _ = _val_tasks()
    ep = int(rec_sel["selected_episode"])
    sha = rec_sel["checkpoint_sha256"]
    ck_path = rec_sel["checkpoint_path"]
    if rec_sel.get("val_seen_mode") == "historical_reuse":
        hinfo = historical_valseen_info(exp, strat)
        if not hinfo:
            return None
        src_journal = Path(hinfo["dir"]) / "journal.jsonl"
        reused = True
        source_label = "historical_valseen_reuse_same_checkpoint"
    else:
        outdir = drl_output_dir(exp, strat, "val_seen")
        if not ((outdir / "DONE").exists() and (outdir / "complete.json").exists()):
            return None
        src_journal = outdir / "journal.jsonl"
        reused = False
        source_label = "new_unified_continuous_2498"
    raw = read_journal(src_journal, drop_partial=False)
    if len(raw) != 2498:
        return None
    aud = audit_rows(raw, tasks, "val_seen", checkpoint_episode=ep, checkpoint_sha256=sha)
    if not aud["audit_pass"]:
        raise RuntimeError(f"{exp}/{strat} full Val-Seen audit failed: {aud['errors'][:5]}")
    if "selected_mec_counts" not in raw[0] and not reused:
        pass
    src_sha = sha256_file(src_journal)
    nr = [_norm_row(r, exp, strat, ALGO_DISPLAY[strat], ep, ck_path, sha, False,
                    src_journal, src_sha, experiment_group=exp) for r in raw]
    if reused:
        for r in nr:
            r["experiment"] = exp  # per-group canonical view; source is shared underlying data
    aud_c = audit_rows(nr, tasks, "val_seen", checkpoint_episode=ep, checkpoint_sha256=sha)
    if not aud_c["audit_pass"]:
        raise RuntimeError(f"{exp}/{strat} canonical Val-Seen audit failed: {aud_c['errors'][:5]}")
    jp, cp = _write_canonical_dataset(ROOT / "val_seen" / exp / strat, nr)
    m = compute_extended_metrics(nr)
    rec = {
        "experiment": exp, "strategy_key": strat, "algorithm": ALGO_DISPLAY[strat],
        "strategy_type": "drl", "checkpoint_episode": ep, "checkpoint_path": ck_path,
        "checkpoint_sha256": sha, "reused_historical": bool(reused),
        "source_journal_path": str(src_journal), "source_journal_sha256": src_sha,
        "canonical_journal": str(jp), "canonical_csv": str(cp),
        "audit_pass": True, "max_actual_formula_error": aud["max_actual_formula_error"],
        "max_history_before_error": aud["max_history_before_error"],
        "max_history_after_error": aud["max_history_after_error"],
        **m,
    }
    _atomic_write(marker, json.dumps(rec, ensure_ascii=False, indent=2) + "\n")
    return rec


def _prepare_experiment_val(exp, stage_num):
    ready = READY / f"STAGE{stage_num}_READY"
    if ready.exists():
        return True
    recs = {}
    for strat in ALGOS:
        r = _prepare_val_strategy(exp, strat)
        if r is None:
            return False
        recs[strat] = r
    # write per-experiment metrics CSV
    rows = []
    for strat in ALGOS:
        r = dict(recs[strat])
        row = {k: v for k, v in r.items() if k != "lcsr_curve_counts"}
        row.update({f"lcsr_{t}": r.get(f"lcsr_{t}") for t in LCSR_THRESHOLDS})
        rows.append(row)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    csvp = DATA / f"{exp.replace('-', '')}_7DRL_VAL_SEEN_METRICS.csv"
    with open(csvp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    # report
    lines = [f"# {exp} 七种 DRL Val-Seen 完整闭环结果（阶段{stage_num}）", "",
             "生成时间：%s" % now_bjt(), "",
             "每个策略一个完整连续非分片 job（2498任务，顺序与 Val-Seen manifest 完全一致）；禁止多片区合并。", "",
             "| 算法 | 选中Ep | 来源 | Avg Original Reward | SR | N_succ/N_fail | L_succ(ms) | C_succ(ms) | SWSE | SWSE×100 | LCSR@120% |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for strat in ALGOS:
        r = recs[strat]
        lines.append(f"| {ALGO_DISPLAY[strat]} | {r['checkpoint_episode']} | {'历史复用（同C1且审计通过）' if r['reused_historical'] else '新跑完整2498'} | "
                     f"{r['avg_reward']:.6f} | {r['sr']*100:.4f}% | {r['n_success']}/{r['n_failure']} | "
                     f"{r['success_avg_single_step_latency_ms']:.4f} | {r['success_avg_cumulative_latency_ms']:.4f} | "
                     f"{r['swse']:.6f} | {r['swse_x100']:.4f} | {r['lcsr_120_pct']:.4f}% |")
    lines.append("")
    _atomic_write(ROOT / f"reports/STAGE{stage_num}_{exp.replace('-', '')}_VALSEEN_REPORT.md", "\n".join(lines) + "\n")
    # manifest
    files = []
    for p in [ROOT / "val_seen" / exp, csvp, ROOT / f"reports/STAGE{stage_num}_{exp.replace('-', '')}_VALSEEN_REPORT.md"]:
        if p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.is_file():
                    files.append({"path": str(q.relative_to(ROOT)), "bytes": q.stat().st_size, "sha256": sha256_file(q)})
        elif p.exists():
            files.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    man = {"stage": stage_num, "experiment": exp, "generated_at": now_bjt(),
           "n_strategies": 7, "n_tasks_per_strategy": 2498, "files": files,
           "metrics_csv_sha256": sha256_file(csvp)}
    _atomic_write(ROOT / f"manifests/STAGE{stage_num}_MANIFEST.json", json.dumps(man, ensure_ascii=False, indent=2) + "\n")
    _atomic_write(ready, now_bjt() + "\n")
    return True


def _prepare_stage2():
    ready = READY / "STAGE2_READY"
    if ready.exists():
        return True
    sel = _load_selected()
    # require all 14 selections
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            if not (sel.get(exp) or {}).get(strat):
                return False
    hd_p = DATA / "historical_dev300_metrics.csv"
    if not hd_p.exists():
        return False
    hd = {}
    with open(hd_p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hd[(r["experiment"], r["strategy_key"], int(r["episode"]))] = r
    inv = {}
    with open(DATA / "checkpoint_inventory.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            inv[(r["experiment"], r["strategy_key"], int(r["checkpoint_episode"]))] = r
    tasks, _, _, _ = _dev_tasks()
    out_rows = []
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            sel_ep = int(sel[exp][strat]["selected_episode"])
            for ep in CANDIDATE_EPISODES:
                h = hd.get((exp, strat, ep))
                if h and str(h.get("reuse_eligible")).lower() == "true":
                    src_j = Path(h["journal_path"])
                    source = "historical_reuse"
                    ck_sha = h["checkpoint_sha256"]
                    ck_path = h["checkpoint_path"]
                    reused = True
                else:
                    out = drl_output_dir(exp, strat, "dev300", ep)
                    if not ((out / "DONE").exists() and (out / "complete.json").exists()):
                        return False
                    src_j = out / "journal.jsonl"
                    source = "new_evaluation"
                    ck_path = str(checkpoint_path(exp, strat, ep))
                    ck_sha = inv[(exp, strat, ep)]["sha256"]
                    reused = False
                raw = read_journal(src_j, drop_partial=False)
                if len(raw) != 300:
                    return False
                aud = audit_rows(raw, tasks, "dev300", checkpoint_episode=ep, checkpoint_sha256=ck_sha)
                if not aud["audit_pass"]:
                    raise RuntimeError(f"Dev300 {exp}/{strat}/ep{ep} audit failed: {aud['errors'][:5]}")
                m = compute_extended_metrics(raw)
                out_rows.append({
                    "experiment": exp, "algorithm_key": strat, "algorithm": ALGO_DISPLAY[strat],
                    "candidate_index": CANDIDATE_EPISODES.index(ep),
                    "episode": ep, "checkpoint_path": ck_path, "checkpoint_sha256": ck_sha,
                    "result_source": source, "source_journal_path": str(src_j),
                    "source_journal_sha256": sha256_file(src_j),
                    "n_rows": len(raw), "audit_pass": True,
                    "dev300_avg_reward": m["avg_reward"], "dev300_sr": m["sr"],
                    "dev300_n_success": m["n_success"], "dev300_n_failure": m["n_failure"],
                    "dev300_success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
                    "dev300_success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"],
                    "dev300_swse": m["swse"], "dev300_lcsr_120": m["lcsr_120"],
                    "is_selected_c1": bool(ep == sel_ep),
                    "selected_c1_episode": sel_ep,
                    "old_selected_episode": sel[exp][strat].get("historical_old_selected_episode"),
                    "changed_checkpoint": sel[exp][strat].get("changed_checkpoint"),
                })
    # write CSV sorted exp/strat/episode
    cols = ["experiment", "algorithm_key", "algorithm", "candidate_index", "episode",
            "checkpoint_path", "checkpoint_sha256", "result_source", "source_journal_path",
            "source_journal_sha256", "n_rows", "audit_pass", "dev300_avg_reward", "dev300_sr",
            "dev300_n_success", "dev300_n_failure", "dev300_success_avg_single_step_latency_ms",
            "dev300_success_avg_cumulative_latency_ms", "dev300_swse", "dev300_lcsr_120",
            "is_selected_c1", "selected_c1_episode", "old_selected_episode", "changed_checkpoint"]
    csvp = DATA / "dev300_all_candidates.csv"
    with open(csvp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in out_rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    # spreadsheets selected summary
    lines = ["# DEV300_C1_RERESCREEN_REPORT — 七种DRL统一候选重筛选", "",
             "生成时间：%s" % now_bjt(), "",
             "候选范围严格限定 Episode 1000–6000（每500一个，共11个候选/算法/组）；禁止使用>6000检查点或训练数据选择。",
             "C1准则：全精度 Dev-300 平均原始 K10-A reward J_C1；统一 tie rule 见 `ALGORITHM_MAPPING_AND_C1_RULE.md`。", "",
             "| 实验组 | 算法 | 旧C1 Ep | 新C1 Ep | 改变 | 新C1 Dev-300 avg reward | SR | L_succ(ms) | Val-Seen模式 |",
             "|---|---|---:|---:|---|---:|---:|---:|---|"]
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            r = sel[exp][strat]
            old = r.get("historical_old_selected_episode")
            lines.append(f"| {exp} | {ALGO_DISPLAY[strat]} | {old if old is not None else 'N/A'} | {r['selected_episode']} | "
                         f"{r['changed_checkpoint']} | {r['dev300_avg_reward']:.12f} | {r['dev300_sr']*100:.4f}% | "
                         f"{r['dev300_success_avg_single_step_latency_ms']:.4f} | {r['val_seen_mode']} |")
    lines += ["", f"- 全部候选数：{len(out_rows)}（154）；历史复用 Dev-300：{sum(1 for r in out_rows if r['result_source']=='historical_reuse')}；新评估：{sum(1 for r in out_rows if r['result_source']=='new_evaluation')}。", ""]
    _atomic_write(ROOT / "reports/DEV300_C1_RERESCREEN_REPORT.md", "\n".join(lines) + "\n")
    _atomic_write(ROOT / "data/dev300_c1_rerescreen_summary.md", "\n".join(lines) + "\n")
    # manifest
    files = []
    for p in [ROOT / "data/dev300_all_candidates.csv", ROOT / "data/c1_selected_checkpoints.csv",
              ROOT / "data/c1_selected_checkpoints.json", ROOT / "data/dev300_c1_rerescreen_summary.md",
              ROOT / "reports/DEV300_C1_RERESCREEN_REPORT.md"]:
        if p.exists():
            files.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    man = {"stage": 2, "generated_at": now_bjt(), "n_candidates": len(out_rows),
           "candidate_episodes": CANDIDATE_EPISODES, "all_episodes_le_6000": True,
           "files": files, "dev300_csv_sha256": sha256_file(csvp)}
    _atomic_write(ROOT / "manifests/STAGE2_MANIFEST.json", json.dumps(man, ensure_ascii=False, indent=2) + "\n")
    _atomic_write(ready, now_bjt() + "\n")
    return True


def run_pending_preparations():
    res = {}
    try:
        res["stage2"] = _prepare_stage2()
    except Exception as e:
        res["stage2_error"] = f"{type(e).__name__}: {e}"
    try:
        res["stage3"] = _prepare_fixed()
    except Exception as e:
        res["stage3_error"] = f"{type(e).__name__}: {e}"
    try:
        res["stage4"] = _prepare_experiment_val("K10-A", 4)
    except Exception as e:
        res["stage4_error"] = f"{type(e).__name__}: {e}"
    try:
        res["stage5"] = _prepare_experiment_val("K11-A", 5)
    except Exception as e:
        res["stage5_error"] = f"{type(e).__name__}: {e}"
    return res


if __name__ == "__main__":
    print(json.dumps(run_pending_preparations(), ensure_ascii=False, indent=2))
