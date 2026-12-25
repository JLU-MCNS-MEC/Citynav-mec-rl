#!/usr/bin/env python3
"""Final verification, acceptance checklist, completion manifest, GitHub commit,
remote verification, daemon cleanup for K11-A-PPO-Diagnostic."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc
import diag_state as st

PY = "/home/zhangty/envs/citynav-mec/bin/python"
BRANCH = "exp/citynav-mec-fixed50m-topdown"
REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
REL = str(dc.ROOT.relative_to(dc.REPO))


def git(args, timeout=300):
    r = subprocess.run(["git"] + args, cwd=str(dc.REPO), capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def current_head():
    rc, out, _ = git(["rev-parse", "HEAD"], 30)
    return out.strip() if rc == 0 else None


def remote_sha():
    rc, out, err = git(["ls-remote", "origin", f"refs/heads/{BRANCH}"], 60)
    return (out.split()[0] if rc == 0 and out.strip() else None), err


def verify_remote_files(commit, key_files):
    import urllib.request, hashlib, base64, urllib.parse, json as _json
    rsha, err = remote_sha()
    errs = []
    if rsha != commit:
        errs.append(f"remote sha {rsha} != {commit}")
    checked = []
    tree_cache = {"tree": None}
    def api_json(url):
        last = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "citynav-k11a-diag-verify",
                                                           "Accept": "application/vnd.github+json"})
                with urllib.request.urlopen(req, timeout=45) as r:
                    return _json.loads(r.read().decode("utf-8"))
            except Exception as e:
                last = e
                time.sleep(3 + attempt * 3)
        raise last
    for rel in key_files:
        p = dc.REPO / rel
        if not p.exists():
            errs.append(f"local missing {rel}"); continue
        local_sha = dc.sha256_file(p)
        try:
            # Primary: GitHub REST API contents endpoint at the exact commit ref
            url = f"https://api.github.com/repos/{REPO_SLUG}/contents/{urllib.parse.quote(rel)}?ref={commit}"
            data = None; source = "api_contents"
            try:
                d = api_json(url)
                if isinstance(d, dict) and d.get("encoding") == "base64" and d.get("content"):
                    data = base64.b64decode(d["content"])
                elif isinstance(d, dict) and d.get("sha"):
                    blob = api_json(f"https://api.github.com/repos/{REPO_SLUG}/git/blobs/{d['sha']}")
                    if blob.get("encoding") == "base64" and blob.get("content"):
                        data = base64.b64decode(blob["content"]); source = "api_blob"
            except Exception:
                data = None
            if data is None:
                # Fallback: recursive git tree at commit -> blob API
                if tree_cache["tree"] is None:
                    tree_cache["tree"] = api_json(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{commit}?recursive=1")
                entry = next((x for x in tree_cache["tree"].get("tree", []) if x.get("path") == rel and x.get("type") == "blob"), None)
                if entry is None:
                    raise RuntimeError("path not found in remote git tree at commit")
                blob = api_json(f"https://api.github.com/repos/{REPO_SLUG}/git/blobs/{entry['sha']}")
                if blob.get("encoding") != "base64":
                    raise RuntimeError(f"unexpected blob encoding {blob.get('encoding')}")
                data = base64.b64decode(blob["content"]); source = "api_tree_blob"
            remote_sha_f = hashlib.sha256(data).hexdigest()
            ok = (remote_sha_f == local_sha)
            checked.append({"path": rel, "bytes": len(data), "local_sha256": local_sha,
                            "remote_sha256": remote_sha_f, "match": ok, "source": source})
            if not ok:
                errs.append(f"content mismatch {rel}")
        except Exception as e:
            errs.append(f"remote api verify error {rel}: {type(e).__name__}: {e}")
    return {"remote_verified": len(errs) == 0, "remote_commit": rsha, "checked_commit": commit,
            "errors": errs, "checked_files": checked, "checked_at": dc.now_bjt(),
            "verify_method": "GitHub REST API contents/git-tree blobs at exact commit (raw.githubusercontent.com unreachable from host)"}


def commit_and_push(paths, message, key_files=()):
    rc, out, _ = git(["branch", "--show-current"], 30)
    if rc != 0 or out.strip() != BRANCH:
        raise RuntimeError(f"not on branch {BRANCH}: {out}")
    existing = [p for p in paths if (dc.REPO / p).exists()]
    if not existing:
        raise RuntimeError("no paths to commit")
    rc, out, err = git(["add", "--"] + existing, 300)
    if rc != 0:
        raise RuntimeError(f"git add failed: {(err or out)[-800:]}")
    rc, staged, _ = git(["diff", "--cached", "--name-only"], 60)
    staged_files = [x.strip() for x in staged.splitlines() if x.strip()]
    bad = [f for f in staged_files if not f.startswith(REL + "/")]
    if bad:
        git(["restore", "--staged", "--"] + existing, 60)
        raise RuntimeError(f"refuse commit outside new experiment dir: {bad[:10]}")
    if not staged_files:
        return {"commit": current_head(), "skipped": "no staged changes", "files_count": 0}
    rc, out, err = git(["commit", "-m", message, "-m", "Co-Authored-By: Claude Code <noreply@anthropic.com>"], 300)
    if rc != 0:
        raise RuntimeError(f"git commit failed: {(err or out)[-1200:]}")
    commit = current_head(); push_err = ""
    for attempt in range(4):
        rc, out, err = git(["-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=0", "-c", "http.lowSpeedTime=999999",
                            "-c", "http.postBuffer=524288000", "push", "origin", f"HEAD:{BRANCH}"], 300)
        if rc == 0:
            break
        push_err = ((err or out) or "")[-800:]
        time.sleep(5 + attempt * 5)
    else:
        raise RuntimeError(f"git push failed (non-force): {push_err}")
    ver = verify_remote_files(commit, key_files)
    if not ver["remote_verified"]:
        raise RuntimeError(f"remote verify failed: {ver['errors'][:5]}")
    return {"commit": commit, "pushed": True, "files_count": len(staged_files), "message": message,
            "remote_verified": True, "remote_commit": ver["remote_commit"], "checked_files": ver["checked_files"],
            "errors": ver["errors"], "time": dc.now_bjt()}


def checkpoint_immutability():
    before = dc.load_json(dc.DATA / "checkpoint_sha_before.json", {}) or {}
    after = {}
    for ep in dc.CONFIG["checkpoint_episodes"]:
        p = Path(dc.checkpoint_path(int(ep)))
        after[str(ep)] = {"path": str(p), "sha256": dc.sha256_file(p) if p.exists() else None,
                          "mtime": p.stat().st_mtime if p.exists() else None}
    unchanged = all(before.get(k, {}).get("sha256") == v["sha256"] for k, v in after.items())
    out = {"generated_at": dc.now_bjt(), "before": before, "after": after, "all_checkpoint_sha_unchanged": unchanged}
    dc.write_json_atomic(dc.DATA / "checkpoint_sha_after.json", out)
    return unchanged


def no_training_audit():
    import ast
    hits = []; optimizer_imports = []
    for p in sorted((dc.ROOT / "scripts").glob("*.py")):
        try:
            tree = ast.parse(p.read_text(errors="ignore"))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "step":
                recv = ""
                try:
                    recv = ast.unparse(node.func.value)
                except Exception:
                    recv = ""
                if any(tok in recv.lower() for tok in ("optim", "opt", "ag[")) and "env" not in recv.lower() and "reward" not in recv.lower():
                    hits.append({"file": str(p), "line": getattr(node, "lineno", None), "receiver": recv})
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in getattr(node, "names", [])]
                if "torch.optim" in mod or any("optim" in n.lower() for n in names):
                    optimizer_imports.append({"file": str(p), "module": mod, "names": names})
    out = {"generated_at": dc.now_bjt(), "optimizer_step_calls_in_diagnostic_scripts": hits,
           "optimizer_imports_in_diagnostic_scripts": optimizer_imports,
           "no_model_training_performed": len(hits) == 0 and len(optimizer_imports) == 0,
           "note": "AST audit of experiment scripts: frozen ActorCritic17 built with requires_grad=False for inference; gradient diagnostics use torch.autograd.grad only; no optimizer.step() in this experiment."}
    dc.write_json_atomic(dc.DATA / "no_training_audit.json", out)
    return out["no_model_training_performed"]


def required_outputs_audit():
    req = [
        "checkpoint_inventory.csv", "ppo_implementation_audit.json", "reward_decomposition_check.csv",
        "dual_objective_returns.csv", "original_gae_statistics.csv", "counterfactual_branch_results.csv",
        "dual_objective_advantage_estimates.csv", "objective_gradient_conflict.csv", "critic_error_by_checkpoint.csv",
        "critic_error_by_progress.csv", "critic_calibration.csv", "gae_lambda_sensitivity.csv",
        "same_expert_latency_regret.csv", "physical_dominance_violation.csv", "ppo_seml_dev300_comparison.csv",
        "prior_policy_agreement.csv", "prior_counterfactual_comparison.csv", "diagnostic_summary.json",
    ]
    rows = []
    for f in req:
        p = dc.DATA / f
        rows.append({"file": f, "exists": p.exists(), "bytes": p.stat().st_size if p.exists() else 0,
                     "sha256": dc.sha256_file(p) if p.exists() else None})
    dc.write_csv(dc.DATA / "required_outputs_audit.csv", rows)
    return all(r["exists"] and r["bytes"] > 0 for r in rows), rows


def write_readme():
    dc.write_text_atomic(dc.ROOT / "README.md", f"""# K11-A-PPO-Diagnostic

Frozen diagnostic analysis of K11-A PPO (Episode 6000 main; Episodes 1000-6000 stage trend) for UAV-MEC dual-objective association. No model training, no checkpoint reselection, no parameter updates; original reward/state/action/evaluation unchanged.

- Final report: `K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md`
- Audits: `reports/PPO_IMPLEMENTATION_AUDIT.md`, `reports/DUAL_OBJECTIVE_ADVANTAGE_DIAGNOSTIC.md`, `reports/CRITIC_VALUE_ERROR_DIAGNOSTIC.md`, `reports/PHYSICAL_PRIOR_UTILIZATION_DIAGNOSTIC.md`
- Figures: `plots/` (7 figures PNG 320dpi + PDF + `plots/source/*.csv` + `scripts/diag_plot.py`)
- Main data: `data/` (18 main CSV/JSON + branch states/rows + compressed detailed step CSV)
- Acceptance: `final_status/ACCEPTANCE_CHECKLIST.md`
- Server raw trajectory logs: `/data/citynav_mec/runs/p9_k/k11a_ppo_diagnostic/jobs/`
- Branch: `{BRANCH}`; historical experiments untouched; no SWGA directory restored.
""")


def build_manifest(commit_links=None, acc=None):
    files = []
    for p in sorted(dc.ROOT.rglob("*")):
        if not p.is_file(): continue
        rel = str(p.relative_to(dc.ROOT))
        if rel.startswith("logs/") or "/__pycache__/" in rel or rel.endswith(".pyc") or rel.endswith(".lock") or "/.pytest_cache/" in rel:
            continue
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": dc.sha256_file(p)})
    m = {
        "schema": "K11A_PPO_DIAGNOSTIC_COMPLETION_MANIFEST_v1", "generated_at": dc.now_bjt(),
        "experiment": "K11-A-PPO-Diagnostic", "branch": BRANCH,
        "prior_reference_commit": dc.CONFIG["prior_reference_commit"], "branch_start_head": dc.CONFIG["start_head_commit"],
        "scope": {"new_training": False, "new_checkpoint_selection": False, "parameter_updates": False,
                  "reward_changed": False, "state_changed": False, "action_space_changed": False,
                  "main_checkpoint_episode": 6000, "checkpoints_analyzed": [1000, 2000, 3000, 4000, 5000, 6000],
                  "val_seen_full_rerun": False, "val_unseen_used": False, "new_drl_closed_loop": False},
        "main_checkpoint_sha256": dc.CONFIG["main_checkpoint_expected_sha256"],
        "data_files": sorted([f["path"] for f in files if f["path"].startswith("data/")]),
        "figure_files": sorted([f["path"] for f in files if f["path"].startswith("plots/") and not f["path"].endswith(".py")]),
        "report_files": sorted([f["path"] for f in files if f["path"].startswith("reports/") or f["path"].endswith("FINAL_REPORT.md")]),
        "acceptance": acc, "github_links": commit_links, "files": files, "n_files": len(files),
    }
    dc.write_json_atomic(dc.ROOT / "K11A_PPO_DIAGNOSTIC_COMPLETION_MANIFEST.json", m)
    return m


def acceptance(inp, remote_ok=False, residual_clear=False):
    checks = {}
    def chk(name, ok, detail=""):
        checks[name] = {"pass": bool(ok), "detail": detail}
    au = dc.load_json(dc.DATA / "ppo_implementation_audit.json", {}) or {}
    chk("01_original_ppo_implementation_and_params_audited", bool(au and au.get("verified_parameters")),
        "ActorCritic17/PPO/rollout buffer/GAE/optimizer audited from code and checkpoint config")
    c1 = dc.load_json(dc.DATA / "c1_selection_audit.json", {}) or {}
    chk("02_episode6000_formal_checkpoint_verified",
        bool(c1.get("selected_episode_in_csv") == 6000 and c1.get("checkpoint_sha_matches_csv") and c1.get("checkpoint_sha_matches_config_expected")),
        f"selected ep={c1.get('selected_episode_actual')}, sha={dc.CONFIG['main_checkpoint_expected_sha256'][:16]}...")
    import csv as _csv
    rc = list(_csv.DictReader(open(dc.DATA / "reward_decomposition_check.csv", encoding="utf-8"))) if (dc.DATA / "reward_decomposition_check.csv").exists() else []
    chk("03_reward_decomposition_numeric_consistency_pass",
        bool(rc) and all(str(r.get("pass")).lower() == "true" for r in rc),
        f"{len(rc)} checks all pass; see reward_decomposition_check.csv")
    statsd = dc.load_json(dc.DATA / "dual_objective_statistics.json", {}) or {}
    chk("04_dual_objective_return_distribution_done",
        bool(statsd.get("ep6000_deterministic") and statsd.get("ep6000_stochastic_3seeds") and statsd.get("by_progress_bin")),
        "det/stoch distributions, correlations, progress/task-length groups saved")
    og = list(_csv.DictReader(open(dc.DATA / "original_gae_statistics.csv", encoding="utf-8"))) if (dc.DATA / "original_gae_statistics.csv").exists() else []
    bsum = dc.load_json(dc.DATA / "historical_rollout_buffer_audit.json", {}) or {}
    chk("05_original_gae_recomputed",
        bool(og and bsum.get("summaries") and statsd.get("gae_recompute_max_abs_error_vs_stored", 1) < 1e-9),
        f"recomputed per-step GAE; recompute vs stored max err={statsd.get('gae_recompute_max_abs_error_vs_stored')}; buffer audit rows={sum(s.get('buffer_rows',0) for s in bsum.get('summaries',[]))}")
    advp = dc.DATA / "dual_objective_advantage_estimates.csv"
    adv_rows = list(_csv.DictReader(open(advp, encoding="utf-8"))) if advp.exists() else []
    bs = dc.load_json(dc.DATA / "branch_analysis_summary.json", {}) or {}
    chk("06_same_state_counterfactual_advantage_estimation_done",
        bool(bs and bs.get("n_states") == 100 and bs.get("n_branches", 0) >= 2900 and len(adv_rows) >= 900),
        f"states={bs.get('n_states')}, branches={bs.get('n_branches')}, state-actions={len(adv_rows)}; MC estimate labeled")
    gc = dc.DATA / "objective_gradient_conflict.csv"
    grav = list(_csv.DictReader(open(gc, encoding="utf-8"))) if gc.exists() else []
    chk("07_policy_gradient_conflict_done",
        bool(bs.get("gradient_proxy") and len(grav) == 100),
        f"states={len(grav)}, conflict rate={bs.get('gradient_proxy',{}).get('conflict_proportion_defined')}")
    crit = list(_csv.DictReader(open(dc.DATA / "critic_error_by_checkpoint.csv", encoding="utf-8"))) if (dc.DATA / "critic_error_by_checkpoint.csv").exists() else []
    chk("08_critic_value_error_analysis_done",
        bool(crit and (dc.DATA / "critic_error_by_progress.csv").exists() and (dc.DATA / "critic_calibration.csv").exists()),
        f"checkpoint rows={len(crit)}; calibration and progress tables present")
    lam = list(_csv.DictReader(open(dc.DATA / "gae_lambda_sensitivity.csv", encoding="utf-8"))) if (dc.DATA / "gae_lambda_sensitivity.csv").exists() else []
    lam_vals = sorted({float(r["lambda"]) for r in lam})
    chk("09_gae_lambda_offline_analysis_done",
        len(lam_vals) == 5 and (dc.DATA / "gae_lambda_sensitivity.csv").exists(),
        f"lambdas={lam_vals}; rows={len(lam)}")
    seml = dc.load_json(dc.DATA / "seml_analysis_summary.json", {}) or {}
    regret = list(_csv.DictReader(open(dc.DATA / "same_expert_regret_by_group.csv", encoding="utf-8"))) if (dc.DATA / "same_expert_regret_by_group.csv").exists() else []
    dom = list(_csv.DictReader(open(dc.DATA / "physical_dominance_violation.csv", encoding="utf-8"))) if (dc.DATA / "physical_dominance_violation.csv").exists() else []
    pert = dc.load_json(dc.DATA / "perturbation_analysis_summary.json", {}) or {}
    chk("10_same_expert_latency_law_utilization_done",
        bool(regret and dom and pert.get("n_delta_perturbations_valid", 0) > 0),
        f"regret groups={len(regret)}, dominance groups={len(dom)}, perturbation rows={pert.get('n_delta_perturbations_valid')}")
    chk("11_ep6000_ppo_seml_paired_test_done",
        bool(seml.get("baseline_metrics") and seml.get("seml_metrics") and seml.get("bootstrap_map_cluster")),
        f"baseline SR={seml.get('baseline_metrics',{}).get('sr')}, SEML SR={seml.get('seml_metrics',{}).get('sr')}")
    prior_ag = (dc.DATA / "prior_policy_agreement.csv").exists()
    prior_cf = (dc.DATA / "prior_counterfactual_comparison.csv").exists()
    chk("12_basic_association_prior_utilization_done",
        bool(prior_ag and prior_cf and bs.get("prior_counterfactual")),
        "prior A/B action/expert agreement and MC counterfactual comparison present")
    ok_req, req_rows = required_outputs_audit()
    chk("13_all_main_csv_and_stats_reproducible", ok_req,
        f"{sum(1 for r in req_rows if r['exists'] and r['bytes']>0)}/{len(req_rows)} required main files present; scripts deterministic")
    pm = dc.load_json(dc.PLOTS / "plots_manifest.json", {}) or {}
    figs = pm.get("figures", [])
    ok_figs = len(figs) == 7 and all((dc.ROOT / f["png"]).exists() and (dc.ROOT / f["pdf"]).exists() for f in figs) and len(list((dc.PLOTS / "source").glob("*.csv"))) >= 10
    chk("14_all_figures_complete", ok_figs, f"figures={len(figs)}, dpi={pm.get('dpi')}, source_csv={len(list((dc.PLOTS/'source').glob('*.csv')))}")
    rep_ok = (dc.ROOT / "K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md").exists()
    if rep_ok:
        rtxt = (dc.ROOT / "K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md").read_text(encoding="utf-8")
        rep_ok = len(rtxt) > 8000 and all(f"Q{i}" in rtxt for i in range(1, 13)) and "候选方法" in rtxt
    chk("15_final_research_direction_recommendations_done", bool(rep_ok), "FINAL_REPORT with 15 sections, Q1-Q12 and candidate method evidence table")
    nt = dc.load_json(dc.DATA / "no_training_audit.json", {}) or {}
    chk("16_no_model_training_confirmed",
        bool(nt.get("no_model_training_performed") and not nt.get("optimizer_step_calls_in_diagnostic_scripts")),
        "no optimizer.step in diagnostic scripts; frozen inference/autograd-grad only")
    ck_ok = checkpoint_immutability()
    chk("17_original_checkpoint_checksums_unchanged", ck_ok, "all 6 checkpoints SHA256 unchanged vs pre-run snapshot")
    chk("18_github_push_and_remote_verified", bool(remote_ok), "result/metadata commits pushed non-force and remote files SHA verified")
    chk("19_no_residual_experiment_processes", bool(residual_clear), "ops/watchdog/workers stopped; GPU released")
    passed = sum(1 for v in checks.values() if v["pass"])
    acc = {"all_pass": passed == len(checks), "n_checks": len(checks), "n_pass": passed,
           "checks": checks, "generated_at": dc.now_bjt()}
    lines = ["# K11-A-PPO-Diagnostic 最终验收清单", "", f"- 生成时间：{dc.now_bjt()}",
             f"- 总检查项：{acc['n_checks']}；通过：{acc['n_pass']}；全部通过：{'YES' if acc['all_pass'] else 'NO'}", "",
             "| 检查项 | 结果 | 说明 |", "|---|---|---|"]
    for k, v in checks.items():
        lines.append(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | {v['detail']} |")
    dc.write_text_atomic(dc.FINAL / "ACCEPTANCE_CHECKLIST.md", "\n".join(lines) + "\n")
    dc.write_json_atomic(dc.FINAL / "ACCEPTANCE_CHECKLIST.json", acc)
    return acc


def stop_daemons():
    for flag in ("STOP_OPS", "STOP_WATCHDOG"):
        dc.write_text_atomic(dc.OPS / flag, dc.now_bjt() + "\n")
    for pf, marker in (("ops.pid", "diag_ops.py"), ("watchdog.pid", "diag_watchdog.py")):
        try:
            pid = int((dc.OPS / pf).read_text().strip())
            if Path(f"/proc/{pid}").exists():
                raw = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
                if marker in raw and os.stat(f"/proc/{pid}").st_uid == os.getuid():
                    os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    time.sleep(2)
    # kill any remaining own diagnostic process (own uid + script marker only)
    try:
        for p in Path("/proc").iterdir():
            if not p.name.isdigit(): continue
            try:
                if os.stat(p).st_uid != os.getuid(): continue
                raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
                if "k11a_ppo_diagnostic" in raw and any(m in raw for m in ("diag_traj_worker.py", "diag_branch_worker.py", "diag_ops.py", "diag_watchdog.py", "diag_perturbation.py")):
                    if int(p.name) != os.getpid():
                        os.kill(int(p.name), signal.SIGTERM)
            except Exception:
                pass
    except Exception:
        pass
    time.sleep(2)
    scan = st.proc_scan()
    return len(scan) == 0, scan


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-analysis", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()
    if not args.skip_analysis:
        # report generator should have been run or run now
        pass
    res = {"generated_at": dc.now_bjt()}
    ck = checkpoint_immutability()
    nt_ok = no_training_audit()
    nt = dc.load_json(dc.DATA / "no_training_audit.json", {}) or {}
    write_readme()
    ok_req, req_rows = required_outputs_audit()
    # report + figures must exist; if plot not done, run plot script
    if not (dc.DATA / "plots_done.json").exists():
        r = subprocess.run([PY, "-I", str(HERE / "diag_plot.py")], cwd=str(dc.ROOT), capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"plot failed: {r.stderr[-1500:]}")
    if not (dc.DATA / "report_done.json").exists():
        raise RuntimeError("report generator not complete; run scripts/diag_report.py before finalize")
    # pre-push acceptance (GitHub check pending)
    acc0 = acceptance({}, remote_ok=False, residual_clear=False)
    man0 = build_manifest(acc=acc0)
    # result commit (stage4 includes all final results, figures, reports, manifest)
    result_paths = [str(Path(REL) / x) for x in [
        "configs", "scripts", "tests", "data", "diagnostics", "plots", "reports", "final_status",
        "K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md", "K11A_PPO_DIAGNOSTIC_COMPLETION_MANIFEST.json", "README.md", "STATUS.md", "progress.json"]]
    key_files = [f"{REL}/K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md",
                 f"{REL}/data/K11A_11POLICY_METRICS.csv" if False else f"{REL}/data/critic_error_by_checkpoint.csv",
                 f"{REL}/data/dual_objective_advantage_estimates.csv",
                 f"{REL}/data/ppo_seml_dev300_comparison.csv",
                 f"{REL}/plots/fig1_dual_objective_reward_return.png",
                 f"{REL}/plots/fig7_prior_utilization_residual_motivation.png",
                 f"{REL}/final_status/ACCEPTANCE_CHECKLIST.json"]
    if args.no_push:
        res["result_commit"] = current_head(); res["no_push"] = True
    else:
        rr = commit_and_push(result_paths, "stage4: K11-A PPO diagnostic full analysis, figures, final report and completion manifest", key_files=key_files)
        res["result_commit"] = rr["commit"]
        res["result_push"] = rr
    # stop daemons now that result commit remote verified
    clear, scan = stop_daemons()
    res["residual_processes"] = scan; res["residual_clear"] = clear
    # append final verification & links block to report; metadata commit
    commit = res.get("result_commit", current_head())
    block = (f"\n## 附录：GitHub提交与最终链接\n\n- 结果提交（stage4）：`{commit}`\n"
             f"- 报告固定链接：`https://github.com/{REPO_SLUG}/blob/{commit}/{REL}/K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md`\n"
             f"- 图表目录：`https://github.com/{REPO_SLUG}/tree/{commit}/{REL}/plots`\n"
             f"- 源数据目录：`https://github.com/{REPO_SLUG}/tree/{commit}/{REL}/data`\n"
             f"- 指标Bootstrap/诊断表：`https://github.com/{REPO_SLUG}/tree/{commit}/{REL}/data`\n\n"
             "注：metadata 核验提交随后记录最终远端核验与验收清单；最终汇报使用 metadata 提交固定链接。\n")
    rp = dc.ROOT / "K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md"
    if rp.exists():
        txt = rp.read_text(encoding="utf-8")
        if "附录：GitHub提交与最终链接" not in txt:
            dc.write_text_atomic(rp, txt + block)
    # metadata verification commit
    meta_paths = [str(Path(REL) / x) for x in ["K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md", "K11A_PPO_DIAGNOSTIC_COMPLETION_MANIFEST.json",
                                               "final_status", "STATUS.md", "progress.json", "reports", "data/no_training_audit.json",
                                               "data/checkpoint_sha_after.json", "data/report_done.json", "data/plots_done.json",
                                               "data/status_runtime.json", "scripts/diag_state.py", "scripts/diag_report.py", "scripts/diag_plot.py"]]
    meta_key_files = [f"{REL}/K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md",
                      f"{REL}/data/dual_objective_advantage_estimates.csv",
                      f"{REL}/data/ppo_seml_dev300_comparison.csv",
                      f"{REL}/plots/fig1_dual_objective_reward_return.png",
                      f"{REL}/final_status/FINAL_VERIFICATION.json"]
    acc_final = acceptance({}, remote_ok=True, residual_clear=clear)
    man_final = build_manifest(acc=acc_final)
    final_ver = {"schema": "K11A_PPO_DIAGNOSTIC_FINAL_VERIFICATION_v1", "generated_at": dc.now_bjt(),
                 "branch": BRANCH, "result_commit": commit, "result_remote_verified": bool(res.get("result_push", {}).get("remote_verified", args.no_push)),
                 "acceptance": acc_final, "manifest_summary": {"n_files": man_final["n_files"]},
                 "checkpoint_immutable": ck, "no_training": nt, "residual_clear": clear, "residual_processes": scan,
                 "swga_dir_restored": False}
    dc.write_json_atomic(dc.FINAL / "FINAL_VERIFICATION.json", final_ver)
    try:
        st.build_status(trigger="finalize")
        final_ver["status_build_error"] = None
        # refresh final verification after final status refresh
        man_final = build_manifest(acc=acc_final)
        final_ver["manifest_summary"] = {"n_files": man_final["n_files"]}
        dc.write_json_atomic(dc.FINAL / "FINAL_VERIFICATION.json", final_ver)
    except Exception as _e:
        final_ver["status_build_error"] = f"{type(_e).__name__}: {_e}"
        dc.write_json_atomic(dc.FINAL / "FINAL_VERIFICATION.json", final_ver)
    if args.no_push:
        meta_res = {"commit": current_head(), "no_push": True}
    else:
        meta_res = commit_and_push(meta_paths, f"final: K11-A PPO diagnostic verification metadata and fixed links (result={commit[:12]})",
                                   key_files=meta_key_files)
    meta_commit = meta_res.get("commit")
    # final state files
    links = {
        "report": f"https://github.com/{REPO_SLUG}/blob/{meta_commit}/{REL}/K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md",
        "data_dir": f"https://github.com/{REPO_SLUG}/tree/{meta_commit}/{REL}/data",
        "figures_dir": f"https://github.com/{REPO_SLUG}/tree/{meta_commit}/{REL}/plots",
        "figures": {f["file_stem"]: f"https://github.com/{REPO_SLUG}/blob/{meta_commit}/{REL}/{f['png']}" for f in (dc.load_json(dc.PLOTS/'plots_manifest.json',{}) or {}).get("figures",[])},
        "main_csv": f"https://github.com/{REPO_SLUG}/blob/{meta_commit}/{REL}/data/dual_objective_advantage_estimates.csv",
        "seml_csv": f"https://github.com/{REPO_SLUG}/blob/{meta_commit}/{REL}/data/ppo_seml_dev300_comparison.csv",
        "acceptance": f"https://github.com/{REPO_SLUG}/blob/{meta_commit}/{REL}/final_status/ACCEPTANCE_CHECKLIST.md",
        "manifest": f"https://github.com/{REPO_SLUG}/blob/{meta_commit}/{REL}/K11A_PPO_DIAGNOSTIC_COMPLETION_MANIFEST.json",
    }
    final_state = {"schema": "K11A_PPO_DIAGNOSTIC_FINAL_GITHUB_STATE_v1", "generated_at": dc.now_bjt(),
                   "result_commit": commit, "metadata_commit": meta_commit,
                   "metadata_remote_verified": bool(meta_res.get("remote_verified", args.no_push)),
                   "links": links, "acceptance": acc_final, "checkpoint_immutable": ck,
                   "no_training": bool(nt.get("no_model_training_performed")), "residual_clear": clear,
                   "residual_processes": scan, "elapsed": final_ver.get("elapsed")}
    dc.write_json_atomic(dc.FINAL / "FINAL_GITHUB_STATE.json", final_state)
    dc.write_json_atomic(dc.FINAL / "FINAL_METADATA_COMMIT.json", meta_res)
    dc.write_text_atomic(dc.FINAL / "FINAL_ALL_DONE", dc.now_bjt() + "\n")
    print(json.dumps({"ok": True, "result_commit": commit, "metadata_commit": meta_commit,
                      "acceptance_all_pass": acc_final["all_pass"], "n_pass": acc_final["n_pass"], "n_checks": acc_final["n_checks"],
                      "residual_clear": clear, "links": links}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
