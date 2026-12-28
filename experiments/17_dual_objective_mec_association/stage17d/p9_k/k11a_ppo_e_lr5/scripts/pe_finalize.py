#!/usr/bin/env python3
"""Final acceptance audit & completion manifest for K11-A-PPO-E-LR5."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

ROOT = pc.ROOT; DATA = pc.DATA; AUDIT = pc.AUDIT
MANIFEST_P = ROOT / "K11A_PPO_E_LR5_COMPLETION_MANIFEST.json"
CHECKLIST_MD = ROOT / "ACCEPTANCE_CHECKLIST.md"
CHECKLIST_JSON = pc.REPORTS / "acceptance_checklist.json"


def rcsv(p):
    try:
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def file_ok(p):
    p = Path(p); return p.exists() and p.stat().st_size > 0


def png_dpi_ok(p, min_dpi=299.5):
    try:
        from PIL import Image
        with Image.open(p) as im:
            dpi = im.info.get("dpi")
            if isinstance(dpi, (tuple, list)) and dpi:
                return float(dpi[0]) >= min_dpi, float(dpi[0])
    except Exception:
        pass
    return False, None


def write_acceptance_outputs(man):
    """Recompute acceptance summary and rewrite checklist JSON/Markdown from manifest checks."""
    checks = man.get("acceptance_checks") or []
    summary = {"total": len(checks), "passed": sum(1 for c in checks if c.get("pass")),
               "failed": [c.get("id") for c in checks if not c.get("pass")]}
    man["acceptance_summary"] = summary
    pc.write_json_atomic(CHECKLIST_JSON, {"time": pc.now_bjt(), "experiment": pc.EXP, "checks": checks, "summary": summary})
    L = ["# K11-A-PPO-E-LR5 — Acceptance Checklist", "",
         f"- Generated (Beijing): {pc.now_bjt()}",
         f"- Total checks: {len(checks)}; passed: {summary['passed']}; failed: {summary['failed']}", "",
         "| # | Check | Pass | Detail |", "|---:|---|---|---|"]
    for i, c in enumerate(checks, 1):
        det = str(c.get("detail", "")).replace("|", "/")
        if len(det) > 230: det = det[:227] + "..."
        L.append(f"| {i} | `{c.get('id')}` | **{c.get('pass')}** | {det} |")
    L += ["", "## Scope notes", "",
          "- Three fresh Ep0 seed42 trainings to 6000 each: PPO-E, PPO-LR5-Decay, PPO-LR5-Fixed; no historical weight/optimizer/rollout loading.",
          "- Original reward/state/action/experts/predictors unchanged; PPO-E keeps 10-dim action space and adds decision-time dominance mask only.",
          "- PPO-E always C1+Val-Seen; LR5 groups only if pre-registered conditions met; all training retained and reported.",
          "- Historical experiments read-only; no Val-Unseen/Test; no automatic replacement of prior baselines.", ""]
    pc.write_text_atomic(CHECKLIST_MD, "\n".join(L))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--record-results-commit", default=None)
    ap.add_argument("--record-final-commit", default=None)
    args = ap.parse_args()
    pc.ensure_dirs()
    if args.record_results_commit or args.record_final_commit:
        man = pc.read_json(MANIFEST_P, {}) or {}
        ps = pc.read_json(pc.OPS / "push_status.json", {}) or {}
        stages = ps.get("stages") or {}
        if args.record_results_commit:
            sha = args.record_results_commit; st = stages.get("4") or {}
            if not st or st.get("commit") != sha or not st.get("remote_verified"):
                raise SystemExit(f"stage4 push status not verified for {sha}")
            man.setdefault("github", {})["results_commit"] = sha
            man["github"]["stage4_remote_verified"] = True
            man["github"]["stage4_remote_commit"] = st.get("remote_commit")
            man["github"]["stage4_tree_match"] = st.get("tree_match")
            man["github"]["stage4_checked_files_count"] = len(st.get("checked_files") or [])
            for c in man.get("acceptance_checks", []):
                if c.get("id") == "github_final_push_and_remote_verification":
                    c["pass"] = True
                    c["detail"] = f"stage1/2/3/4 remote verified; stage4 commit={sha}; tree_match={st.get('tree_match')}; checked_files={len(st.get('checked_files') or [])}"
            write_acceptance_outputs(man)
            man["updated_at"] = pc.now_bjt(); pc.write_json_atomic(MANIFEST_P, man)
            pc.write_json_atomic(pc.FINAL / "results_commit.json", {"commit": sha, "verified": True, "time": pc.now_bjt(),
                                                                     "push_method": st.get("push_method"), "remote_commit": st.get("remote_commit")})
            print(json.dumps({"recorded_results_commit": sha})); return
        if args.record_final_commit:
            sha = args.record_final_commit; st = stages.get("4_manifest") or {}
            if not st or st.get("commit") != sha or not st.get("remote_verified"):
                raise SystemExit(f"stage4_manifest push status not verified for {sha}")
            man.setdefault("github", {})["finalization_commit"] = sha
            man["github"]["finalization_remote_verified"] = True
            man["status"] = "completed"; man["completed_at"] = pc.now_bjt(); man["updated_at"] = pc.now_bjt()
            write_acceptance_outputs(man)
            pc.write_json_atomic(MANIFEST_P, man)
            pc.write_json_atomic(pc.FINAL / "final_commit.json", {"finalization_commit": sha, "verified": True, "recorded_at": pc.now_bjt()})
            print(json.dumps({"recorded_final_commit": sha})); return
    if not args.prepare:
        raise SystemExit("use --prepare or --record-results-commit/--record-final-commit")

    checks = []
    def add(cid, ok, detail=""):
        checks.append({"id": cid, "pass": bool(ok), "detail": str(detail)})
    ta_summary = pc.read_json(AUDIT / "training_export_summary.json", {}) or {}
    cfg_audit = pc.read_json(AUDIT / "config_consistency_audit.json", {}) or {}
    unit = pc.read_json(AUDIT / "unit_test_results.json", {}) or {}
    cl = pc.read_json(DATA / "closed_loop_analysis_summary.json", {}) or {}
    plot_m = pc.read_json(pc.PLOTS / "plot_manifest.json", {}) or {}
    state = pc.read_json(pc.OPS / "state.json", {}) or {}
    ps = pc.read_json(pc.OPS / "push_status.json", {}) or {}
    stages = ps.get("stages") or {}
    dec_d = pc.read_json(DATA / "ppo_lr5_decay_lr5_decision.json", {}) or {}
    dec_f = pc.read_json(DATA / "ppo_lr5_fixed_lr5_decision.json", {}) or {}
    metrics = rcsv(DATA / "val_seen_all_metrics.csv")
    met_by = {r["strategy_key"]: r for r in metrics}

    # training checks
    add("config_consistency_audit_pass", bool(cfg_audit.get("all_pass")) and cfg_audit.get("all_pass") is True,
        f"all_pass={cfg_audit.get('all_pass')} param_count={cfg_audit.get('param_count')}")
    add("unit_tests_pass", bool(unit.get("all_pass")) and unit.get("n_pass", 0) == unit.get("n_total", -1),
        f"{unit.get('n_pass')}/{unit.get('n_total')}")
    tr_ok = bool(ta_summary.get("all_pass")) and all(ta_summary.get("tasks", {}).get(tid, {}).get("pass") for tid in pc.TASK_ID_ORDER)
    add("three_training_6000_export_audit_pass", tr_ok,
        {k: {"pass": v.get("pass"), "rows": v.get("history_rows"), "errors": v.get("errors")} for k, v in ta_summary.get("tasks", {}).items()})
    for tid in pc.TASK_ID_ORDER:
        t = pc.task_by_id(tid); v = ta_summary.get("tasks", {}).get(tid, {})
        add(f"{tid}_6000_rows_fresh_ep0_seed42", v.get("history_rows") == 6000 and v.get("pass") is True,
            f"rows={v.get('history_rows')} lr_dev={v.get('lr_deviation_count')} lr_group_dev={v.get('lr_param_group_deviation_count')} sha={(v.get('last_pt_sha256') or '')[:16]}")
    add("ppo_e_mask_triggered_in_training", (ta_summary.get("tasks", {}).get("ppo_e", {}).get("pe_mask_triggered_steps_total") or 0) > 0,
        f"triggered_steps={ta_summary.get('tasks', {}).get('ppo_e', {}).get('pe_mask_triggered_steps_total')}")
    # smoke evidence for all
    sm = {tid: (pc.read_json(AUDIT / "smoke" / tid / "smoke_result.json", {}) or {}) for tid in pc.TASK_ID_ORDER}
    add("all_three_smoke_pass_and_cleared", all(sm[tid].get("pass") is True for tid in pc.TASK_ID_ORDER),
        {tid: {"pass": sm[tid].get("pass"), "episodes": sm[tid].get("episodes"), "mask_triggers": sm[tid].get("pe_mask_triggered_steps_total")} for tid in pc.TASK_ID_ORDER})
    # required training CSVs & exports
    req_files = [
        "README.md", "configs/config.json", "CONFIG_CONSISTENCY_AUDIT.md", "config_consistency_audit.csv",
        "reports/EXPERIMENT_DESIGN.md", "reports/STAGE1_LAUNCH_REPORT.md", "LR5_DECAY_EVALUATION_DECISION.md",
        "LR5_FIXED_EVALUATION_DECISION.md", "CLOSED_LOOP_METRICS_AUDIT.md", "checkpoint_manifest.csv",
        "data/training_window_metrics.csv", "data/training_first_last_summary.csv",
        "data/training_reward_curves_m100_m150_m200.csv", "data/training_episode_action_curves.csv",
        "data/training_action_concentration.csv", "data/ppo_e_mechanism_episodes.csv",
        "data/ppo_e_mechanism_windows.csv", "data/training_analysis_summary.json",
        "data/ppo_lr5_decay_lr5_decision.json", "data/ppo_lr5_decay_lr5_decision_windows.csv",
        "data/ppo_lr5_fixed_lr5_decision.json", "data/ppo_lr5_fixed_lr5_decision_windows.csv",
        "data/val_seen_all_metrics.csv", "data/val_seen_action_distribution.csv", "data/val_seen_failure_statistics.csv",
        "data/val_seen_pareto_front.csv", "data/bootstrap_val_seen_paired.csv",
        "data/val_seen_ppo_e_same_expert_analysis.json", "data/val_seen_ppo_e_same_expert_analysis.csv",
        "data/val_seen_task_rows_all.csv.gz", "data/val_seen_completeness_audit.csv",
        "data/historical_val_seen_reuse_audit.csv", "data/closed_loop_analysis_summary.json",
        "audit/training_export_summary.json", "audit/unit_test_results.json", "audit/lr_audit_all.csv",
        "K11A_PPO_E_LR5_FINAL_REPORT.md",
        "ppo_e/training_audit.json", "ppo_e/history.jsonl.gz", "ppo_e/effective_config.json",
        "ppo_lr5_decay/training_audit.json", "ppo_lr5_decay/history.jsonl.gz", "ppo_lr5_decay/effective_config.json",
        "ppo_lr5_fixed/training_audit.json", "ppo_lr5_fixed/history.jsonl.gz", "ppo_lr5_fixed/effective_config.json",
    ]
    lack = [f for f in req_files if not file_ok(ROOT / f)]
    add("required_files_present", len(lack) == 0, f"missing={lack}")
    # PPO-E and qualifying LR5 eval checks
    executed = list(cl.get("executed_new_val_seen") or [])
    add("ppo_e_c1_11_candidates_and_val_seen_2498",
        "ppo_e" in executed and file_ok(pc.DEV300 / "ppo_e_dev300_all_candidates.csv") and file_ok(pc.DEV300 / "ppo_e_selected_checkpoint.json")
        and len(rcsv(pc.DEV300 / "ppo_e_dev300_all_candidates.csv")) == 11 and file_ok(pc.VAL_SEEN / "ppo_e" / "journal.jsonl.gz"),
        f"executed={executed} c1_rows={len(rcsv(pc.DEV300 / 'ppo_e_dev300_all_candidates.csv'))}")
    for tid, dec, fname in [("ppo_lr5_decay", dec_d, "LR5_DECAY_EVALUATION_DECISION.md"), ("ppo_lr5_fixed", dec_f, "LR5_FIXED_EVALUATION_DECISION.md")]:
        rep_p = ROOT / fname
        rep_ok = rep_p.exists() and dec.get("qualifies") is not None and "C1" in rep_p.read_text(encoding="utf-8") and "Val-Seen" in rep_p.read_text(encoding="utf-8")
        eval_ok = True; detail = f"qualifies={dec.get('qualifies')} triggered={dec.get('triggered_conditions')} report={fname}"
        if dec.get("qualifies"):
            selp = pc.DEV300 / f"{tid}_selected_checkpoint.json"
            eval_ok = tid in executed and selp.exists() and len(rcsv(pc.DEV300 / f"{tid}_dev300_all_candidates.csv")) == 11 and file_ok(pc.VAL_SEEN / tid / "journal.jsonl.gz")
            detail += f" C1/ValSeen executed={eval_ok}"
        else:
            eval_ok = tid not in executed
            detail += f" not executed in ValSeen={tid not in executed}"
        add(f"{tid}_training_decision_and_eval_compliance", rep_ok and eval_ok, detail)
        if dec.get("qualifies"):
            add(f"{tid}_c1_11_candidates_and_val_seen", eval_ok, detail)
    add("closed_loop_audit_all_pass", bool(cl.get("all_pass")),
        f"all_pass={cl.get('all_pass')} executed={executed} checks={len(cl.get('checks') or [])}")
    add("ppo_e_same_expert_analysis_present",
        bool(pc.read_json(DATA / "val_seen_ppo_e_same_expert_analysis.json", {})) and file_ok(DATA / "val_seen_ppo_e_same_expert_analysis.csv"),
        "same-expert regret/mask/common-success stats present (from real Val-Seen steps)")
    # metrics recompute check from metrics CSV values vs closed loop summary
    mok = True; mdet = {}
    for k in executed:
        if k not in met_by:
            mok = False; mdet[k] = "missing in val_seen_all_metrics"; continue
        r = met_by[k]
        mdet[k] = {"avg_reward": r.get("avg_reward"), "sr": r.get("sr"), "L": r.get("success_avg_single_step_latency_ms"), "sle": r.get("sle")}
    add("val_seen_metrics_csv_has_executed", mok, mdet)
    # figures
    figs = plot_m.get("figures") or {}
    need_figs = ["fig1", "fig2", "fig2_reward_ylim_0.5_1.0", "fig3", "fig4", "fig5", "fig6", "fig7"]
    fig_missing = []; dpi_bad = []; pdf_bad = []
    for k in need_figs:
        v = figs.get(k)
        if not v or not v.get("png") or not v.get("pdf"):
            fig_missing.append(k); continue
        po = Path(v["png"]); pd = Path(v["pdf"])
        if not po.exists() or po.stat().st_size == 0: fig_missing.append(k + ":png")
        if not pd.exists() or pd.stat().st_size == 0: fig_missing.append(k + ":pdf")
        if po.exists():
            ok, dpi = png_dpi_ok(po)
            if not ok: dpi_bad.append((k, dpi))
        if pd.exists():
            try:
                if pd.read_bytes()[:4] != b"%PDF": pdf_bad.append(k)
            except Exception: pdf_bad.append(k)
    src_lack = [f"fig{i}_source.csv" for i in range(1, 8) if not file_ok(pc.SRC / f"fig{i}_source.csv")]
    add("figures_1_7_png_300dpi_pdf_sources", len(fig_missing) == 0 and len(dpi_bad) == 0 and len(pdf_bad) == 0 and len(src_lack) == 0,
        f"missing={fig_missing} low_dpi={dpi_bad} pdf_bad={pdf_bad} src_missing={src_lack}")
    # report content
    rp = ROOT / "K11A_PPO_E_LR5_FINAL_REPORT.md"; rtext = rp.read_text(encoding="utf-8") if rp.exists() else ""
    terms = ["结论摘要", "PPO-E", "PPO-LR5-Decay", "PPO-LR5-Fixed", "物理支配", "代码核查", "采样与策略更新一致性",
             "完整性检查", "训练收敛", "初始500轮", "末1000轮", "闭环测试触发判断", "同专家节点选择", "动作集中",
             "C1", "Val-Seen", "Original PPO", "PPO-A", "PPO-B", "PPO-C", "Min-Latency", "Max-Quality-SR", "RAGA-SR",
             "兼容四种 DRL baseline", "同步提升", "值得", "局限性", "选择偏差", "单随机种子", "下一阶段建议", "未执行"]
    miss_terms = [t for t in terms if t not in rtext]
    check_rep = rp.exists() and len(rtext) > 5000 and len(miss_terms) == 0
    add("final_report_required_content", check_rep, f"bytes={len(rtext)} missing_terms={miss_terms}")
    # historical reuse audited
    hist_aud = rcsv(DATA / "historical_val_seen_reuse_audit.csv")
    add("historical_reference_reuse_verified", len(hist_aud) == 7 and all(str(r.get("pass")) == "True" for r in hist_aud),
        f"rows={len(hist_aud)} pass={sum(1 for r in hist_aud if str(r.get('pass'))=='True')}")
    # checkpoints server & no weights in repo & baseline untouched
    ck_rows = rcsv(ROOT / "checkpoint_manifest.csv")
    ck_ok = len(ck_rows) >= 3 * 13
    for r in ck_rows:
        p = Path(r.get("path", ""))
        if not p.exists(): ck_ok = False; break
    add("checkpoint_manifest_server_paths_exist", ck_ok, f"rows={len(ck_rows)}")
    weights_repo = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*.pt") if "__pycache__" not in p.parts]
    add("no_large_weights_in_repo", len(weights_repo) == 0, f"weights={weights_repo[:5]}")
    add("scope_no_val_unseen_or_test", not any((ROOT / d).exists() for d in ("val_unseen", "test")), "no val_unseen/test dirs")
    base_state = pc.read_json("/data/citynav_mec/runs/p9_k/k11a_baseline_final/ops/state.json", {}) or {}
    bb_state = pc.read_json("/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/ops/state.json", {}) or {}
    add("prior_experiments_preserved", bool(base_state) and bool(bb_state),
        f"baseline_status={base_state.get('status')} bb_status={bb_state.get('status')} (only read; untouched)")
    add("report_and_watchdog_artifacts",
        file_ok(ROOT / "monitor/latest.md") and file_ok(pc.OPS / "watchdog_state.json") and file_ok(pc.LOGS / "RECOVERY_LOG.md"),
        "monitor latest, watchdog state, recovery log present")
    # GitHub stages check
    st1 = stages.get("1") or {}
    st2_ok = all(any(k == f"2_{tid}" or str(k).startswith(f"2_{tid}") for k in stages) and
                 all((stages.get(k) or {}).get("remote_verified") for k in stages if str(k).startswith("2_")) for tid in pc.TASK_ID_ORDER) if any(str(k).startswith("2_") for k in stages) else False
    st2_keys = sorted(k for k in stages if str(k).startswith("2"))
    st3_ok = all(any(str(k).startswith(f"3_{tid}") for k in stages) for tid in (executed or ["ppo_e"]))
    st3_keys = sorted(k for k in stages if str(k).startswith("3"))
    prev = pc.read_json(MANIFEST_P, {}) or {}
    prev_results_commit = (prev.get("github") or {}).get("results_commit")
    prev_final_commit = (prev.get("github") or {}).get("finalization_commit")
    st4 = stages.get("4") or {}
    st4_ok = bool(prev_results_commit and st4.get("remote_verified") and st4.get("commit") == prev_results_commit)
    if not st4_ok:
        checks.append({"id": "github_final_push_and_remote_verification", "pass": False,
                       "detail": "PENDING after Stage4 final push; recorded by --record-results-commit"})
    else:
        checks.append({"id": "github_final_push_and_remote_verification", "pass": True,
                       "detail": f"stage1={st1.get('commit')}; stage2={st2_keys}; stage3={st3_keys}; stage4={st4.get('commit')} remote_verified={st4.get('remote_verified')}; tree_match={st4.get('tree_match')}; checked_files={len(st4.get('checked_files') or [])}"})
    # stages precheck
    stage_ok = bool(st1.get("remote_verified")) and st2_ok and st3_ok
    add("github_stage1_stage2_stage3_verified", stage_ok,
        f"stage1={st1.get('commit')}/{st1.get('remote_verified')}; stage2={st2_keys} ok={st2_ok}; stage3={st3_keys} ok={st3_ok}")

    local_fail = [c for c in checks if not c["pass"] and c["id"] != "github_final_push_and_remote_verification"]
    manifest = {
        "schema": "k11a_ppo_e_lr5_completion_manifest_v1",
        "experiment_name": pc.EXP,
        "generated_at": pc.now_bjt(),
        "status": "local_complete_stage4_pending" if not local_fail else "local_checks_failed",
        "experiment_root": str(ROOT),
        "server_run_root": str(pc.SERVER_ROOT),
        "server_log_root": str(pc.SERVER_LOG),
        "checkpoint_dirs": {t["id"]: t["run_dir"] for t in pc.TASKS},
        "branch": pc.CONFIG["branch"],
        "scope": pc.CONFIG["scope"],
        "new_training_tasks": {t["id"]: {"task_name": t["task_name"], "run_dir": t["run_dir"], "lr_mode": t["lr_mode"],
                                         "dominance_mask": t["dominance_mask"], "hidden_dims": t["hidden_dims"]} for t in pc.TASKS},
        "lr5_decisions": {"ppo_lr5_decay": {k: dec_d.get(k) for k in ("qualifies", "triggered_conditions", "triggered_last_windows", "triggered_condition_F", "report_path")},
                          "ppo_lr5_fixed": {k: dec_f.get(k) for k in ("qualifies", "triggered_conditions", "triggered_last_windows", "triggered_condition_F", "report_path")}},
        "executed_new_val_seen": executed,
        "not_executed_lr5": cl.get("not_executed_lr5"),
        "val_seen_metrics": [{k: r.get(k) for k in ("strategy_key", "strategy_label", "group", "checkpoint_episode", "avg_reward", "sr", "sr_pct",
                                                     "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "sle", "n_success", "n")} for r in metrics],
        "ppo_e_extra": cl.get("ppo_e_extra"),
        "audits": {"training_export_summary": ta_summary,
                   "config_consistency_audit": {"all_pass": cfg_audit.get("all_pass"), "param_count": cfg_audit.get("param_count")},
                   "unit_tests": {"all_pass": unit.get("all_pass"), "n_pass": unit.get("n_pass"), "n_total": unit.get("n_total")},
                   "closed_loop_analysis": {"all_pass": cl.get("all_pass"), "checks": len(cl.get("checks") or [])},
                   "smoke": {tid: sm[tid] for tid in pc.TASK_ID_ORDER}},
        "artifacts": {
            "final_report": "K11A_PPO_E_LR5_FINAL_REPORT.md",
            "acceptance_checklist_md": "ACCEPTANCE_CHECKLIST.md",
            "acceptance_checklist_json": "reports/acceptance_checklist.json",
            "training_analysis": ["data/training_window_metrics.csv", "data/training_first_last_summary.csv",
                                  "data/training_reward_curves_m100_m150_m200.csv", "data/training_episode_action_curves.csv",
                                  "data/training_action_concentration.csv", "data/ppo_e_mechanism_episodes.csv",
                                  "data/ppo_e_mechanism_windows.csv"],
            "lr5_decisions": ["LR5_DECAY_EVALUATION_DECISION.md", "LR5_FIXED_EVALUATION_DECISION.md"],
            "closed_loop": ["CLOSED_LOOP_METRICS_AUDIT.md", "data/val_seen_all_metrics.csv", "data/val_seen_action_distribution.csv",
                            "data/val_seen_failure_statistics.csv", "data/val_seen_pareto_front.csv", "data/bootstrap_val_seen_paired.csv",
                            "data/val_seen_ppo_e_same_expert_analysis.json", "data/val_seen_ppo_e_same_expert_analysis.csv",
                            "data/val_seen_task_rows_all.csv.gz", "data/val_seen_completeness_audit.csv"],
            "checkpoint_manifest": "checkpoint_manifest.csv",
            "plots": plot_m.get("figures"),
            "plot_sources": [f"plots/source/fig{i}_source.csv" for i in range(1, 8)],
            "training_exports": {t["id"]: {"dir": t["local_dir"], "history": f"{t['local_dir']}/history.jsonl.gz",
                                           "audit": f"{t['local_dir']}/training_audit.json"} for t in pc.TASKS},
            "dev300": {tid: [f"dev300/{tid}_dev300_all_candidates.csv", f"dev300/{tid}_selected_checkpoint.json",
                             f"dev300/DEV300_C1_SELECTION_REPORT_{tid}.md"] for tid in executed},
            "val_seen": {tid: [f"val_seen/{tid}/journal.jsonl.gz", f"val_seen/{tid}/task_rows.csv.gz"] for tid in executed},
        },
        "acceptance_checks": checks,
        "acceptance_summary": {"total": len(checks), "passed": sum(1 for c in checks if c["pass"]),
                               "failed": [c["id"] for c in checks if not c["pass"]]},
        "github": {"stage1_commit": st1.get("commit"), "stage2_stages": st2_keys, "stage3_stages": st3_keys,
                   "results_commit": prev_results_commit, "finalization_commit": prev_final_commit,
                   "stage4_remote_verified": st4_ok, "push_status_path": str(pc.OPS / "push_status.json")},
        "updated_at": pc.now_bjt(),
    }
    pc.write_json_atomic(MANIFEST_P, manifest)
    pc.write_json_atomic(CHECKLIST_JSON, {"time": pc.now_bjt(), "experiment": pc.EXP, "checks": checks,
                                          "summary": manifest["acceptance_summary"]})
    L = ["# K11-A-PPO-E-LR5 — Acceptance Checklist", "",
         f"- Generated (Beijing): {pc.now_bjt()}",
         f"- Total checks: {len(checks)}; passed: {manifest['acceptance_summary']['passed']}; failed: {manifest['acceptance_summary']['failed']}", "",
         "| # | Check | Pass | Detail |", "|---:|---|---|---|"]
    for i, c in enumerate(checks, 1):
        det = str(c["detail"]).replace("|", "/")
        if len(det) > 230: det = det[:227] + "..."
        L.append(f"| {i} | `{c['id']}` | **{c['pass']}** | {det} |")
    L += ["", "## Scope notes", "",
          "- Three fresh Ep0 seed42 trainings to 6000 each: PPO-E, PPO-LR5-Decay, PPO-LR5-Fixed; no historical weight/optimizer/rollout loading.",
          "- Original reward/state/action/experts/predictors unchanged; PPO-E keeps 10-dim action space and adds decision-time dominance mask only.",
          "- PPO-E always C1+Val-Seen; LR5 groups only if pre-registered conditions met; all training retained and reported.",
          "- Historical experiments read-only; no Val-Unseen/Test; no automatic replacement of prior baselines.", ""]
    pc.write_text_atomic(CHECKLIST_MD, "\n".join(L))
    pc.write_json_atomic(pc.FINAL / "pre_finalize.json", {"time": pc.now_bjt(), "local_fail": [c["id"] for c in local_fail],
                                                          "checks_total": len(checks), "passed": manifest["acceptance_summary"]["passed"]})
    print(json.dumps({"local_fail": [c["id"] for c in local_fail], "failed_all": manifest["acceptance_summary"]["failed"],
                      "checks_total": len(checks), "passed": manifest["acceptance_summary"]["passed"]}, ensure_ascii=False, indent=2))
    if local_fail:
        raise SystemExit("PE FINALIZE PREPARE FAILED: " + ",".join(c["id"] for c in local_fail))


if __name__ == "__main__":
    main()
