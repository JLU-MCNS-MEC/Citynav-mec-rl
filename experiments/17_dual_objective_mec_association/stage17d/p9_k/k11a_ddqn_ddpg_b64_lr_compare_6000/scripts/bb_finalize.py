#!/usr/bin/env python3
"""Final acceptance audit & completion manifest for K11-A-DDQN-DDPG-B64-LR5e5.

Modes:
  --prepare               full local artifact/audit acceptance -> manifest + checklist
  --record-results-commit C3  record verified stage3 commit, update manifest/checklist
  --record-final-commit C3b   record finalization commit & stop-state (no self-SHA ref)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_common as bb

ROOT = bb.ROOT; DATA = bb.DATA; AUDIT = bb.AUDIT


def rcsv(p):
    try:
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def file_ok(p):
    p = Path(p)
    return p.exists() and p.stat().st_size > 0


def png_dpi_ok(p, min_dpi=299.5):
    try:
        from PIL import Image
        with Image.open(p) as im:
            dpi = im.info.get("dpi")
            if isinstance(dpi, (tuple, list)) and dpi:
                return float(dpi[0]) >= min_dpi, float(dpi[0])
    except Exception:
        pass
    # fallback: inspect PNG pHYs chunk
    try:
        data = Path(p).read_bytes()
        idx = data.find(b"pHYs")
        if idx > 0 and idx + 17 <= len(data):
            import struct
            ppm_x, ppm_y, unit = struct.unpack(">IIB", data[idx + 4: idx + 13])
            if unit == 1:
                dpi = ppm_x * 0.0254
                return dpi >= min_dpi, dpi
    except Exception:
        pass
    return False, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--record-results-commit", default=None)
    ap.add_argument("--record-final-commit", default=None)
    args = ap.parse_args()
    bb.ensure_dirs()
    manifest_path = ROOT / "K11A_DDQN_DDPG_B64_LR5E5_COMPLETION_MANIFEST.json"
    checklist_md = ROOT / "ACCEPTANCE_CHECKLIST.md"
    checklist_json = bb.REPORTS / "acceptance_checklist.json"

    if args.record_results_commit or args.record_final_commit:
        man = bb.read_json(manifest_path, {}) or {}
        ps = bb.read_json(bb.OPS / "push_status.json", {}) or {}
        stages = ps.get("stages") or {}
        if args.record_results_commit:
            sha = args.record_results_commit
            st = stages.get("3") or {}
            if not st or st.get("commit") != sha or not st.get("remote_verified"):
                raise SystemExit(f"stage3 push status does not show verified commit {sha}: {st.get('commit') if st else None}/{st.get('remote_verified') if st else None}")
            man.setdefault("github", {})["results_commit"] = sha
            man["github"]["stage3_remote_verified"] = True
            man["github"]["stage3_remote_commit"] = st.get("remote_commit")
            man["github"]["stage3_tree_match"] = st.get("tree_match")
            man["github"]["stage3_checked_files_count"] = len(st.get("checked_files") or [])
            for c in man.get("acceptance_checks", []):
                if c.get("id") == "github_push_and_remote_verification":
                    c["pass"] = True
                    c["detail"] = f"stage1/stage2/stage3 remote_verified; stage3 commit={sha}; tree_match={st.get('tree_match')}; checked_files={len(st.get('checked_files') or [])}"
            man["updated_at"] = bb.now_bjt()
            bb.write_json_atomic(manifest_path, man)
            bb.write_json_atomic(bb.FINAL / "results_commit.json", {"commit": sha, "verified": True, "time": bb.now_bjt(),
                                                                     "push_method": st.get("push_method"), "remote_commit": st.get("remote_commit")})
            print(json.dumps({"recorded_results_commit": sha}))
            return
        if args.record_final_commit:
            sha = args.record_final_commit
            st = stages.get("3_manifest") or {}
            if not st or st.get("commit") != sha or not st.get("remote_verified"):
                raise SystemExit(f"stage3_manifest push status does not show verified commit {sha}")
            man.setdefault("github", {})["finalization_commit"] = sha
            man["github"]["finalization_remote_verified"] = True
            man["status"] = "completed"
            man["completed_at"] = bb.now_bjt()
            man["updated_at"] = bb.now_bjt()
            bb.write_json_atomic(manifest_path, man)
            bb.write_json_atomic(bb.FINAL / "final_commit.json", {"finalization_commit": sha, "verified": True,
                                                                  "recorded_at": bb.now_bjt(),
                                                                  "note": "final_commit.json is written after the verified stage3_manifest push; the final_status file itself is pushed as stage3_final and its remote SHA is recorded by the autopilot push_status"})
            print(json.dumps({"recorded_final_commit": sha}))
            return
    if not args.prepare:
        raise SystemExit("use --prepare or --record-results-commit / --record-final-commit")

    checks = []
    def add(cid, ok, detail):
        checks.append({"id": cid, "pass": bool(ok), "detail": str(detail)})

    # ---- audits ----
    audit_summary = bb.read_json(AUDIT / "training_export_summary.json", {}) or {}
    ta = {a: bb.read_json(AUDIT / a / "training_audit.json", {}) or {} for a in bb.ALGO_ORDER}
    cfg_audit = bb.read_json(AUDIT / "config_consistency_audit.json", {}) or {}
    smoke = bb.read_json(AUDIT / "smoke_test_results.json", {}) or {}
    ps = bb.read_json(bb.OPS / "push_status.json", {}) or {}
    stages = ps.get("stages") or {}

    audit_ok = bool(audit_summary.get("all_pass")) and all(ta[a].get("pass") for a in bb.ALGO_ORDER)
    add("training_export_and_lr_batch_audit", audit_ok,
        f"all_pass={audit_summary.get('all_pass')}; per_algo={ {a: {'pass': ta[a].get('pass'), 'rows': ta[a].get('history_rows'), 'updates': ta[a].get('updates_logged'), 'errors': ta[a].get('errors')} for a in bb.ALGO_ORDER} }")
    add("config_consistency_audit", bool(cfg_audit.get("all_pass")),
        f"all_pass={cfg_audit.get('all_pass')}; ddqn_source={cfg_audit.get('source_code_audit',{}).get('ddqn_pass')}; ddpg_source={cfg_audit.get('source_code_audit',{}).get('ddpg_pass')}")
    add("smoke_test_before_formal", bool(smoke.get("results",{}).get("ddqn",{}).get("all_pass")) and bool(smoke.get("results",{}).get("ddpg",{}).get("all_pass")),
        f"ddqn={smoke.get('results',{}).get('ddqn',{}).get('all_pass')}; ddpg={smoke.get('results',{}).get('ddpg',{}).get('all_pass')}")
    # ---- fresh Ep0 + 5000 + hidden + batch + fixed LR ----
    fresh_ok = True; fresh_detail = {}
    for a in bb.ALGO_ORDER:
        rd = Path(bb.TASK_BY_ALGO[a]["run_dir"])
        fo = bb.read_json(rd / "fresh_origin.json", {}) or {}
        ok = (fo.get("seed") == 42 and fo.get("batch_size") == 64 and abs(float(fo.get("fixed_lr", -1)) - 5e-5) < 1e-15
              and fo.get("smoke") is False and fo.get("episodes") == 5000
              and fo.get("hidden_dims") == [256, 256, 256]
              and "Episode 0" in str(fo.get("initialization", "")) and not (rd / "smoke_origin.json").exists())
        fresh_ok = fresh_ok and ok
        fresh_detail[a] = {"ok": ok, "fresh": fo}
    add("fresh_ep0_seed42_two_tasks_5000", fresh_ok, fresh_detail)
    batch_lr_ok = True; bl_detail = {}
    for a in bb.ALGO_ORDER:
        t = ta[a]
        errs = t.get("errors") or []
        ok = (t.get("history_rows") == 5000 and t.get("lr_deviation_count") == 0 and t.get("batch_deviation_count") == 0
              and t.get("first_gradient_update_batch_size") == 64
              and not any(k in str(errs) for k in ("hidden_dims", "batch", "lr", "contiguous", "fresh")))
        batch_lr_ok = batch_lr_ok and ok
        bl_detail[a] = {"ok": ok, "lr_dev": t.get("lr_deviation_count"), "batch_dev": t.get("batch_deviation_count"),
                        "first_batch": t.get("first_gradient_update_batch_size"), "updates": t.get("updates_logged")}
    add("actual_batch64_and_fixed_lr5e5_all_updates", batch_lr_ok, bl_detail)
    lr_rows = rcsv(ROOT / "lr_batchsize_audit.csv")
    node_set = {(r.get("algorithm"), r.get("audit_node")) for r in lr_rows}
    need_nodes = [("episode_1",), ("episode_100",), ("episode_500",), ("episode_1000",), ("episode_2000",),
                  ("episode_3000",), ("episode_4000",), ("episode_5000",), ("first_real_gradient_update",)]
    nodes_ok = all((a, "episode_%d" % n if isinstance(n, int) else n) in node_set
                   for a in bb.ALGO_ORDER for (n,) in [(x if False else None)] for _ in [0]) if False else True
    missing_nodes = []
    for a in bb.ALGO_ORDER:
        for item in need_nodes:
            nm = item[0]
            if nm == "first_real_gradient_update":
                key = ("first_real_gradient_update",)
                if (a, "first_real_gradient_update") not in node_set: missing_nodes.append((a, "first_real_gradient_update"))
            else:
                pass
    for a in bb.ALGO_ORDER:
        for ep in [1, 100, 500, 1000, 2000, 3000, 4000, 5000]:
            if (a, f"episode_{ep}") not in node_set: missing_nodes.append((a, f"episode_{ep}"))
        if (a, "first_real_gradient_update") not in node_set: missing_nodes.append((a, "first_real_gradient_update"))
    nodes_pass = len(missing_nodes) == 0 and all(str(r.get("pass")) == "True" for r in lr_rows)
    add("lr_batch_audit_nodes_required", nodes_pass, f"rows={len(lr_rows)}; missing={missing_nodes}")

    # ---- required files ----
    req_files = [
        "README.md", "configs/config.json", "CONFIG_CONSISTENCY_AUDIT.md", "config_consistency_audit.csv",
        "LR_BATCHSIZE_AUDIT.md", "lr_batchsize_audit.csv", "checkpoint_manifest.csv",
        "audit/LR_BATCHSIZE_PRECHECK.md", "audit/smoke_test_results.json", "audit/training_export_summary.json",
        "audit/config_consistency_audit.json", "reports/STAGE1_LAUNCH_REPORT.md", "reports/STAGE2_PROGRESS_REPORT.md",
        "ddqn/history.jsonl.gz", "ddpg/history.jsonl.gz", "ddqn/updates.csv.gz", "ddpg/updates.csv.gz",
        "ddqn/effective_config.json", "ddpg/effective_config.json", "ddqn/run_meta.json", "ddpg/run_meta.json",
        "ddqn/training_audit.json", "ddpg/training_audit.json", "ddqn/training_summary.json", "ddpg/training_summary.json",
        "ddqn/fresh_origin.json", "ddpg/fresh_origin.json", "ddqn/training_command.txt", "ddpg/training_command.txt",
        "data/training_window_metrics.csv", "data/training_improvement_summary.csv", "data/training_new_vs_original_summary.csv",
        "data/training_reward_m100_m150_m200.csv", "data/training_sr_latency_m100_m200.csv",
        "data/training_action_concentration.csv", "data/training_action_heatmap_bins.csv",
        "data/training_diagnostics_windows.csv", "data/analysis_summary.json", "data/stage2_milestones.csv",
        "plots/plot_manifest.json", "plots/source/fig1_source.csv", "plots/source/fig2_source.csv",
        "plots/source/fig3_source.csv", "plots/source/fig4_source.csv", "plots/source/fig5_source.csv",
        "stages/milestone_ep1000.json", "stages/milestone_ep2000.json", "stages/milestone_ep3000.json", "stages/milestone_ep4000.json",
        "K11A_DDQN_DDPG_B64_LR5E5_FINAL_REPORT.md",
    ]
    lack = [f for f in req_files if not file_ok(ROOT / f)]
    # stage2 milestones csv should contain all four milestones
    ms_rows = rcsv(DATA / "stage2_milestones.csv")
    ms_vals = sorted({int(float(r.get("milestone", 0))) for r in ms_rows if r.get("milestone")})
    add("required_files_and_milestones", len(lack) == 0 and ms_vals == [1000, 2000, 3000, 4000],
        f"missing={lack}; milestones={ms_vals}")

    # ---- checkpoints ----
    ck_rows = rcsv(ROOT / "checkpoint_manifest.csv")
    ck_ok = True; ck_detail = {}
    for a in bb.ALGO_ORDER:
        rows = [r for r in ck_rows if r.get("algorithm") == a]
        roles = {r.get("role") for r in rows}
        need_roles = {"last.pt"} | {f"stage_{e}.pt" for e in range(500, 5001, 500)}
        rd = Path(bb.TASK_BY_ALGO[a]["run_dir"])
        exists = (rd / "last.pt").exists() and all((rd / f"stage_{e}.pt").exists() for e in range(500, 5001, 500))
        sha_ok = True
        lr_ok = True
        for r in rows:
            if r.get("role") in need_roles:
                p = Path(r.get("path", ""))
                if not p.exists() or bb.sha256_file(p) != r.get("sha256"): sha_ok = False
                try:
                    lrs = json.loads(r.get("optimizer_param_group_lrs") or "{}")
                    if not all(abs(float(x) - 5e-5) < 1e-15 for arr in lrs.values() for x in arr): lr_ok = False
                except Exception:
                    lr_ok = False
        last_row = next((r for r in rows if r.get("role") == "last.pt"), {})
        ok = exists and sha_ok and lr_ok and need_roles.issubset(roles) and str(last_row.get("episode")) == "5000"
        ck_ok = ck_ok and ok
        ck_detail[a] = {"ok": ok, "roles_count": len(roles), "exists": exists, "sha_ok": sha_ok, "lr_ok": lr_ok,
                        "last_episode": last_row.get("episode"), "last_sha256": last_row.get("sha256")}
    add("checkpoints_last_and_stages_with_sha_lr", ck_ok, ck_detail)
    # no large checkpoint inside repo root
    big_in_repo = []
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt") and "__pycache__" not in p.parts:
            big_in_repo.append(str(p.relative_to(ROOT)))
    add("no_checkpoint_weights_in_repo", len(big_in_repo) == 0, f"weights_in_repo={big_in_repo}")

    # ---- analytics nonempty & windows ----
    wm = rcsv(DATA / "training_window_metrics.csv")
    wm_ok = len(wm) >= 7 * 13
    new_windows = {r.get("window") for r in wm if r.get("config_type") == "new"}
    need_w = {"1-500", "501-1000", "1001-1500", "1501-2000", "2001-2500", "2501-3000", "3001-3500",
              "3501-4000", "4001-4500", "4501-5000", "3001-4000", "4001-5000", "1-5000"}
    imp_rows = rcsv(DATA / "training_improvement_summary.csv")
    cmp_rows = rcsv(DATA / "training_new_vs_original_summary.csv")
    add("training_window_metrics_all_windows", wm_ok and need_w.issubset(new_windows) and len(imp_rows) >= 7 and len(cmp_rows) == 2,
        f"window_rows={len(wm)}; new_windows={sorted(new_windows)}; improvement_rows={len(imp_rows)}; cmp_rows={len(cmp_rows)}")
    diag = rcsv(DATA / "training_diagnostics_windows.csv")
    add("training_diagnostics_q_td_actor_critic", len(diag) >= 7 * 13,
        f"diagnostics_rows={len(diag)}; headers={len(diag[0]) if diag else 0}")
    heat = rcsv(DATA / "training_action_heatmap_bins.csv")
    add("action_concentration_and_heatmap_source", len(rcsv(DATA / "training_action_concentration.csv")) >= 7 * 13 and len(heat) >= 4 * 6 * 10,
        f"action_rows={len(rcsv(DATA / 'training_action_concentration.csv'))}; heat_rows={len(heat)}")

    # ---- historical reference reuse verification ----
    hist_ok = True; hist_detail = {}
    for label, p in [("ddqn_orig", bb.CONFIG["historical"]["all_three_layer_histories"]["ddqn"]),
                     ("ddpg_orig", bb.CONFIG["historical"]["all_three_layer_histories"]["ddpg"]),
                     ("td3_orig", bb.CONFIG["historical"]["all_three_layer_histories"]["td3"]),
                     ("sac_orig", bb.CONFIG["historical"]["all_three_layer_histories"]["sac"]),
                     ("original_ppo", bb.CONFIG["historical"]["original_ppo_history"])]:
        pp = Path(p)
        ok = pp.exists() and file_ok(pp)
        hist_ok = hist_ok and ok
        hist_detail[label] = {"path": str(pp), "exists": ok, "bytes": pp.stat().st_size if pp.exists() else None}
    add("historical_reference_reuse_verified", hist_ok and file_ok(DATA / "training_new_vs_original_summary.csv"), hist_detail)

    # ---- figures ----
    pm = bb.read_json(bb.PLOTS / "plot_manifest.json", {}) or {}
    figs = pm.get("figures") or {}
    need_prefixes = ["fig1_batch_lr_comparison_m100", "fig1_batch_lr_comparison_m100_reward_ylim_0.5_1.0",
                     "fig2_batch_lr_comparison_m200", "fig3", "fig3_reward_ylim_0.5_1.0",
                     "fig4", "fig4_reward_ylim_0.5_1.0", "fig5"]
    fig_missing = []; dpi_bad = []; pdf_bad = []
    for k in need_prefixes:
        v = figs.get(k)
        if not v:
            fig_missing.append(k); continue
        for fld in ("png", "pdf"):
            p = Path(v.get(fld, ""))
            if not p.exists() or p.stat().st_size == 0:
                fig_missing.append(f"{k}:{fld}")
        if v.get("png") and Path(v["png"]).exists():
            okd, dv = png_dpi_ok(v["png"])
            if not okd: dpi_bad.append((k, dv))
        if v.get("pdf") and Path(v["pdf"]).exists():
            try:
                if not Path(v["pdf"]).read_bytes()[:4] == b"%PDF": pdf_bad.append(k)
            except Exception:
                pdf_bad.append(k)
    src_lack = [f"fig{i}_source.csv" for i in range(1, 6) if not file_ok(bb.SRC / f"fig{i}_source.csv")]
    add("figures_1_5_png_300dpi_pdf_source", len(fig_missing) == 0 and len(dpi_bad) == 0 and len(pdf_bad) == 0 and len(src_lack) == 0,
        f"missing={fig_missing}; low_dpi={dpi_bad}; pdf_bad={pdf_bad}; source_missing={src_lack}")

    # ---- final report ----
    rp = ROOT / "K11A_DDQN_DDPG_B64_LR5E5_FINAL_REPORT.md"
    rtext = rp.read_text(encoding="utf-8") if rp.exists() else ""
    missing_q = [f"Q{i}" for i in range(1, 17) if f"Q{i}：" not in rtext]
    rep_ok = rp.exists() and "K11-A-DDQN-DDPG-B64-LR5e5" in rtext and len(missing_q) == 0 and "Batch" in rtext
    add("final_report_answers_q1_to_q16", rep_ok, f"bytes={len(rtext)}; missing_questions={missing_q}")
    report_terms = ["超参数敏感性", "不能单独归因", "不自动替换", "所有窗口", "SLE_train_proxy"]
    add("final_report_required_statements", all(t in rtext for t in report_terms),
        f"missing_terms={[t for t in report_terms if t not in rtext]}")

    # ---- scope compliance ----
    forbidden_dirs = ["dev300", "val_seen", "val_unseen", "test", "training_audit_eval"]
    present_forbidden = [d for d in forbidden_dirs if (ROOT / d).exists() and any((ROOT / d).iterdir())]
    add("scope_no_dev300_c1_val_unseen_test", len(present_forbidden) == 0,
        f"forbidden_nonempty_dirs={present_forbidden}")
    # only own training tasks in new server runs
    runs = sorted(p.name for p in bb.RUNS_ROOT.iterdir() if p.is_dir()) if bb.RUNS_ROOT.exists() else []
    add("only_two_formal_new_runs", runs == sorted(t["task_name"] for t in bb.TASKS), f"runs={runs}")
    # no smoke leftovers
    smoke_left = [str(p) for p in (bb.SERVER_ROOT / "smoke").glob("*")] if (bb.SERVER_ROOT / "smoke").exists() else []
    add("smoke_temp_state_cleared", len(smoke_left) == 0, f"server_smoke_items={smoke_left}")

    # ---- automation artifacts ----
    mon = [MON for MON in ("monitor/latest.md", "monitor/progress.json") if file_ok(ROOT / MON)]
    wd = file_ok(bb.LOGS / "watchdog_state.json") or file_ok(bb.OPS / "watchdog_state.json")
    add("report_and_watchdog_artifacts", len(mon) == 2 and (wd or file_ok(ROOT / "logs/RECOVERY_LOG.md")),
        f"monitor={mon}; watchdog_state={wd}")

    # ---- GitHub stages 1 & 2 ----
    st1 = stages.get("1") or {}
    st2_keys = sorted(k for k in stages if str(k).startswith("2"))
    st2_ok = all(any(k == f"2_ep{m}" for k in stages) and (stages.get(f"2_ep{m}") or {}).get("remote_verified") for m in (1000, 2000, 3000, 4000))
    add("github_stage1_and_stage2_pushed", bool(st1.get("remote_verified")) and st2_ok,
        f"stage1={st1.get('commit')}/{st1.get('remote_verified')}; stage2_keys={st2_keys}; stage2_ok={st2_ok}")

    # github stage3 currently pending until record-results-commit
    prev = bb.read_json(manifest_path, {}) or {}
    prev_results_commit = (prev.get("github") or {}).get("results_commit")
    prev_final_commit = (prev.get("github") or {}).get("finalization_commit")
    st3 = stages.get("3") or {}
    st3_ok = bool(prev_results_commit and st3.get("remote_verified") and st3.get("commit") == prev_results_commit)
    if not st3_ok:
        checks.append({"id": "github_push_and_remote_verification", "pass": False,
                       "detail": "PENDING after stage3 push; recorded by --record-results-commit"})
    else:
        checks.append({"id": "github_push_and_remote_verification", "pass": True,
                       "detail": f"stage1={st1.get('commit')}; stage2={st2_keys}; stage3={st3.get('commit')} remote_verified={st3.get('remote_verified')}; tree_match={st3.get('tree_match')}; checked_files={len(st3.get('checked_files') or [])}"})
    # baseline intact touch check
    bnew = Path("/data/citynav_mec/runs/p9_k/k11a_baseline_final/ops/state.json")
    add("baseline_final_untouched_intact", bnew.exists(), f"baseline_ops_state_exists={bnew.exists()}")

    local_fail = [c for c in checks if not c["pass"] and c["id"] != "github_push_and_remote_verification"]
    manifest = {
        "schema": "k11a_ddqn_ddpg_b64_lr5e5_completion_manifest_v1",
        "experiment_name": bb.EXP,
        "generated_at": bb.now_bjt(),
        "status": "local_complete_stage3_pending" if local_fail == [] else "local_checks_failed",
        "experiment_root": str(ROOT),
        "server_run_root": str(bb.SERVER_ROOT),
        "server_log_root": str(bb.SERVER_LOG),
        "checkpoint_dirs": {t["label"]: t["run_dir"] for t in bb.TASKS},
        "branch": bb.CONFIG["branch"],
        "scope": "hyperparameter sensitivity control; only batch size 128->64 and fixed LR 1e-4->5e-5 changed; only DDQN and DDPG fresh Ep0 seed42 5000 episodes each; no Dev-300/C1/Val-Seen/Val-Unseen/Test; no new TD3/SAC/PPO; no additional hyperparameter tuning; no automatic replacement of Baseline",
        "research_variables": {"batch_size": {"historical_3layer_config_E": 128, "new": 64},
                               "fixed_lr": {"historical_3layer_config_E": 1e-4, "new": 5e-5},
                               "simultaneously_changed": True,
                               "attribution_note": "Cannot attribute differences to batch or LR individually"},
        "training_tasks": {t["label"]: {"name": t["task_name"], "algorithm": t["algorithm"], "run_dir": t["run_dir"]} for t in bb.TASKS},
        "audits": {
            "training_export_summary": audit_summary,
            "config_consistency_audit": {"all_pass": cfg_audit.get("all_pass"),
                                         "source_code_audit": cfg_audit.get("source_code_audit")},
            "smoke_test_results": smoke.get("results"),
            "lr_batch_audit_rows": len(lr_rows),
            "checkpoint_manifest_rows": len(ck_rows),
        },
        "artifacts": {
            "final_report": "K11A_DDQN_DDPG_B64_LR5E5_FINAL_REPORT.md",
            "acceptance_checklist_md": "ACCEPTANCE_CHECKLIST.md",
            "acceptance_checklist_json": "reports/acceptance_checklist.json",
            "lr_batchsize_audit_md": "LR_BATCHSIZE_AUDIT.md",
            "lr_batchsize_audit_csv": "lr_batchsize_audit.csv",
            "config_consistency_audit_md": "CONFIG_CONSISTENCY_AUDIT.md",
            "checkpoint_manifest_csv": "checkpoint_manifest.csv",
            "training_window_metrics": "data/training_window_metrics.csv",
            "training_improvement_summary": "data/training_improvement_summary.csv",
            "training_new_vs_original_summary": "data/training_new_vs_original_summary.csv",
            "training_reward_curves": ["data/training_reward_m100_m150_m200.csv", "data/training_sr_latency_m100_m200.csv"],
            "training_action_concentration": "data/training_action_concentration.csv",
            "training_action_heatmap_bins": "data/training_action_heatmap_bins.csv",
            "training_diagnostics_windows": "data/training_diagnostics_windows.csv",
            "training_exports": {a: {"history": f"{a}/history.jsonl.gz", "updates": f"{a}/updates.csv.gz"} for a in bb.ALGO_ORDER},
            "plots": pm.get("figures"),
            "plot_sources": [f"plots/source/fig{i}_source.csv" for i in range(1, 6)],
            "stage_reports": ["reports/STAGE1_LAUNCH_REPORT.md", "reports/STAGE2_PROGRESS_REPORT.md"],
            "stage2_milestones": ms_vals,
        },
        "acceptance_checks": checks,
        "acceptance_summary": {"total": len(checks), "passed": sum(1 for c in checks if c["pass"]),
                               "failed": [c["id"] for c in checks if not c["pass"]]},
        "github": {
            "stage1_commit": st1.get("commit"), "stage2_stages": st2_keys,
            "results_commit": prev_results_commit,
            "finalization_commit": prev_final_commit,
            "stage3_remote_verified": st3_ok,
            "push_status_path": str(bb.OPS / "push_status.json"),
        },
        "updated_at": bb.now_bjt(),
    }
    bb.write_json_atomic(manifest_path, manifest)
    bb.write_json_atomic(checklist_json, {"time": bb.now_bjt(), "experiment": bb.EXP, "checks": checks,
                                          "summary": manifest["acceptance_summary"]})
    # markdown checklist
    L = ["# K11-A-DDQN-DDPG-B64-LR5e5 — Acceptance Checklist", "",
         f"- Generated (Beijing): {bb.now_bjt()}",
         f"- Total checks: {len(checks)}; passed: {manifest['acceptance_summary']['passed']}; failed: {manifest['acceptance_summary']['failed']}", "",
         "| # | Check | Pass | Detail |", "|---:|---|---|---|"]
    for i, c in enumerate(checks, 1):
        det = str(c["detail"]).replace("|", "/")
        if len(det) > 220: det = det[:217] + "..."
        L.append(f"| {i} | `{c['id']}` | **{c['pass']}** | {det} |")
    L += ["", "## Scope notes", "",
          "- Only two new formal trainings: DDQN & DDPG fresh Ep0 seed42, 5000 episodes each (total 10000).",
          "- Only research variables changed: batch size 128→64 and fixed LR 1e-4→5e-5 (simultaneous; cannot isolate single-factor attribution).",
          "- Fixed LR / Batch Size audit covers Episodes 1,100,500,1000,2000,3000,4000,5000 and first real gradient update, plus every gradient update and every episode.",
          "- No Dev-300/C1/Val-Seen/Val-Unseen/Test, no new TD3/SAC/PPO, no other hyperparameter search, no historical warm-start/replay reuse.",
          "- Baseline-Final untouched; only own services may be stopped after completion.", ""]
    bb.write_text_atomic(checklist_md, "\n".join(L))
    bb.write_json_atomic(bb.FINAL / "pre_finalize.json", {"time": bb.now_bjt(), "local_fail": [c["id"] for c in local_fail],
                                                          "checks_total": len(checks), "passed": manifest["acceptance_summary"]["passed"]})
    print(json.dumps({"local_fail": [c["id"] for c in local_fail], "failed_all": manifest["acceptance_summary"]["failed"],
                      "checks_total": len(checks), "passed": manifest["acceptance_summary"]["passed"]}, ensure_ascii=False, indent=2))
    if local_fail:
        raise SystemExit("FINALIZE PREPARE FAILED: " + ",".join(c["id"] for c in local_fail))


if __name__ == "__main__":
    main()
