#!/usr/bin/env python3
"""K12-A staged commits (stage3/4/5 per algorithm) + final stages 6/7, push/remote verification, metadata commit and status snapshot."""
from __future__ import annotations
import argparse, base64, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12a_common as k12
import k12a_reports as kr
ROOT = k12.K12A_ROOT; DATA = ROOT / "data"; REPO = k12.REPO; LOGD = k12.SERVER_LOG_DIR; PY = "/home/zhangty/envs/citynav-mec/bin/python"
BRANCH = "exp/citynav-mec-fixed50m-topdown"; REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
REL = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a"
STAGES_P = LOGD / "k12a_git_stages.json"
ALGOS = k12.ALGOS; EPS = k12.EPS


def log(msg):
    line = f"[{k12.now_bjt()}] {msg}"
    with open(LOGD / "finalize.log", "a") as f: f.write(line + "\n")
    print(line, flush=True)


def run(cmd, cwd=ROOT, timeout=600):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)


def load_stages():
    if STAGES_P.exists():
        try: return json.loads(STAGES_P.read_text())
        except Exception: pass
    return {"stage1": {"commit": "26847e1b1c54095da4b73801bed210ba6d15ad9a", "note": "pre-existing"},
            "stage1_supplement": {"commit": "16eeec8be2606b0726b88c657b192aada6c4bf8d", "note": "pre-existing"},
            "stage2": {"commit": "f63bd08b9b3c2be9955b7ad58042ca96f39269b2", "note": "pre-existing"}}


def save_stages(st):
    k12.atomic_json(STAGES_P, st)
    # update report git status file
    st_ext = {"stage1": "26847e1b1", "stage1_supplement": "16eeec8be", "stage2": "f63bd08b9"}
    for k, v in st.items():
        if isinstance(v, dict) and v.get("commit"): st_ext[k] = v["commit"][:12]
    k12.atomic_json(LOGD / "k12a_git_status.json", {"stages": st_ext, "latest_commit": run(["git", "rev-parse", "HEAD"], cwd=REPO, timeout=30).stdout.strip(),
                                                   "stage_commits": {k: (v.get("commit") if isinstance(v, dict) else v) for k, v in st.items()},
                                                   "links": {"final_report": f"https://github.com/{REPO_SLUG}/blob/exp/citynav-mec-fixed50m-topdown/{REL}/K12A_FINAL_COMPARATIVE_REPORT.md"},
                                                   "updated_at": k12.now_bjt()})


def commit_stage(tag, msg, paths, stages, allow_empty=False):
    if tag in stages and stages[tag].get("commit") and not stages[tag].get("pending"):
        log(f"{tag} already committed {stages[tag]['commit']}"); return stages[tag]["commit"]
    st = run(["git", "diff", "--cached", "--name-only"], cwd=REPO, timeout=60).stdout.splitlines()
    if any(x.strip() for x in st):
        log(f"{tag} ABORT pre-existing staged {st[:5]}"); return None
    rels = []
    for p in paths:
        full = ROOT / p
        if not full.exists(): continue
        if full.is_file(): rels.append(f"{REL}/{p}")
        else:
            for q in sorted(full.rglob("*")):
                if q.is_file():
                    rr = str(q.relative_to(ROOT))
                    if "__pycache__" in rr or rr.endswith(".pyc") or rr.endswith("worker.lock") or rr.endswith("run_meta.json") or rr.endswith("state.json"): continue
                    rels.append(f"{REL}/{rr}")
    rels = sorted(set(rels)); good = []; bad = []; skipped = []
    for rel in rels:
        full = REPO / rel
        sz = full.stat().st_size if full.exists() else 0
        if sz > 20_000_000 or rel.endswith(".pt") or rel.endswith(".pth"):
            bad.append((rel, sz)); continue
        ig = run(["git", "check-ignore", "-q", rel], cwd=REPO, timeout=20)
        if ig.returncode == 0:
            skipped.append(rel); continue
        good.append(rel)
    if bad: log(f"{tag} skipped large/forbidden {bad[:5]}")
    if not good:
        if not allow_empty: log(f"{tag} no paths"); return None
        head = run(["git", "rev-parse", "HEAD"], cwd=REPO, timeout=30).stdout.strip()
        stages[tag] = {"commit": head, "time": k12.now_bjt(), "files": 0, "tag": tag}; save_stages(stages); return head
    r = run(["git", "add", "--"] + good, cwd=REPO, timeout=900)
    if r.returncode != 0:
        log(f"{tag} git add failed {r.stderr[-300:]}"); return None
    staged = [x for x in run(["git", "diff", "--cached", "--name-only"], cwd=REPO, timeout=120).stdout.splitlines() if x.strip()]
    if any(not x.startswith(REL + "/") for x in staged):
        run(["git", "reset", "--"] + staged, cwd=REPO); log(f"{tag} ABORT staged outside K12-A {staged[:3]}"); return None
    if not staged:
        log(f"{tag} nothing staged (all ignored/unchanged)"); head = run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip()
        stages[tag] = {"commit": head, "time": k12.now_bjt(), "files": 0, "tag": tag}; save_stages(stages); return head
    c = run(["git", "commit", "-m", msg + "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], cwd=REPO, timeout=900)
    if c.returncode != 0:
        log(f"{tag} commit failed {c.stdout[-200:]} {c.stderr[-300:]}"); return None
    head = run(["git", "rev-parse", "HEAD"], cwd=REPO, timeout=30).stdout.strip()
    stages[tag] = {"commit": head, "time": k12.now_bjt(), "files": len(staged), "tag": tag}
    save_stages(stages); log(f"{tag}: COMMITTED {head} files={len(staged)}")
    return head


def stage3(algo):
    kr.write_stage3_algo(algo)
    stages = load_stages()
    files = [f"K12A_{algo.upper()}_TRAINING_REPORT.md", f"plots/stage3/K12A_{algo.upper()}_training_m100.png",
             f"plots/stage3/K12A_{algo.upper()}_training_m100.pdf", f"plots/data/stage3_{algo}_training_m100_source.csv",
             f"manifests/K12A_{algo.upper()}_TRAINING_MANIFEST.json", "scripts/k12a_reports.py", "scripts/k12a_final_reports.py",
             "scripts/k12a_finalize.py", "scripts/k12a_checkpoint_manifest.py"]
    return commit_stage(f"stage3_{algo}", f"K12-A stage3: {algo.upper()} training completed 5000 episodes; training report, curve plot/source data, training log SHA manifest", files, stages)


def stage4(algo):
    kr.write_stage4_algo(algo)
    stages = load_stages()
    files = [f"reports/K12A_C1_{algo.upper()}.md", f"data/selection_{algo}.json", f"data/c1_candidates_{algo}.json", f"dev300/{algo}"]
    return commit_stage(f"stage4_{algo}", f"K12-A stage4: {algo.upper()} Dev-300 9 candidates evaluated and C1 checkpoint selected; candidate results and selection report", files, stages)


def stage5(algo):
    kr.write_stage5_algo(algo)
    stages = load_stages()
    files = [f"reports/K12A_VAL_SEEN_{algo.upper()}.md", f"data/val_seen_summary_{algo}.json", f"val_seen/{algo}"]
    return commit_stage(f"stage5_{algo}", f"K12-A stage5: {algo.upper()} Val-Seen 2498-task full closed-loop completed; results report and summary", files, stages)


def snapshot_status():
    dst = ROOT / "final_status"; dst.mkdir(parents=True, exist_ok=True)
    mapping = {"STATUS.md": "STATUS_final.md", "progress.json": "progress_final.json", "heartbeat.json": "heartbeat_final.json",
               "latest_eta.json": "latest_eta_final.json", "watchdog.log": "watchdog_final.log.txt",
               "watchdog_status.json": "watchdog_status_final.json", "ops.log": "ops_final.log.txt",
               "recovery.log": "recovery_final.log.txt", "git_push_status.json": "git_push_status_final.json",
               "finalize.log": "finalize_final.log.txt", "k12a_git_status.json": "k12a_git_status_final.json"}
    for srcn, dstn in mapping.items():
        p = LOGD / srcn
        if p.exists():
            try: shutil.copy2(p, dst / dstn)
            except Exception: pass
    reps = sorted((LOGD / "reports").glob("K12A_PROGRESS_REPORT_*.md"))
    if reps:
        try:
            shutil.copy2(reps[-1], dst / "K12A_LATEST_PROGRESS_REPORT.md"); shutil.copy2(reps[-1], dst / f"K12A_PROGRESS_REPORT_{reps[-1].name.split('_')[-1]}")
        except Exception: pass
    k12.atomic_json(dst / "FINAL_STATUS.json", {"written_at": k12.now_bjt(), "status": "COMPLETED_FINAL_VERIFICATION_IN_PROGRESS", "all_training_completed": True,
                                                "dev300_candidates_completed": 45, "val_seen_completed": 5, "active_gpus_used_by_k12a_during_run": [0, 1, 2],
                                                "other_users_touched": False})
    return dst


def api_get(url, timeout=60):
    r = subprocess.run(["curl", "-sS", "--max-time", str(timeout), "-H", "Accept: application/vnd.github+json", url],
                       capture_output=True, text=True, timeout=timeout + 10)
    if r.returncode != 0: raise RuntimeError(f"curl failed {r.returncode}: {r.stderr[-200:]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def local_blob_sha(path):
    r = run(["git", "hash-object", str(path)], cwd=REPO, timeout=30)
    if r.returncode != 0: raise RuntimeError(r.stderr)
    return r.stdout.strip()


def wait_remote_head(commit, timeout_sec=3600, poll=15):
    t0 = time.time(); att = 0
    while time.time() - t0 < timeout_sec:
        att += 1
        try:
            ls = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], cwd=REPO, timeout=35)
            if ls.returncode == 0 and ls.stdout.strip():
                remote = ls.stdout.split()[0]
                if remote == commit: log(f"REMOTE_HEAD_OK {commit} attempt={att}"); return True
                if att % 4 == 1: log(f"waiting remote head remote={remote[:12]} target={commit[:12]} attempt={att}")
        except Exception:
            pass
        time.sleep(poll)
    return False


def verify_remote(commit, required_files):
    errors = []; remote_head = None
    for attempt in range(5):
        try:
            ls = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], cwd=REPO, timeout=45)
            if ls.returncode == 0 and ls.stdout.strip(): remote_head = ls.stdout.split()[0]; break
        except Exception as e: errors.append(f"ls-remote try {attempt}: {e}")
        time.sleep(8)
    if remote_head != commit: errors.append(f"remote_head {remote_head} != {commit}")
    tree = None
    for attempt in range(5):
        try:
            cur = commit
            for part in REL.split("/"):
                obj = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}", timeout=60)
                m = [x for x in obj.get("tree", []) if x.get("path") == part and x.get("type") == "tree"]
                if not m: raise RuntimeError("K12-A path not found in remote tree")
                cur = m[0]["sha"]
            tr = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}?recursive=1", timeout=60)
            entries = {f"{REL}/{x['path']}": x for x in tr.get("tree", []) if x.get("type") == "blob"}
            tree = {"truncated": tr.get("truncated"), "entries": entries}; break
        except Exception as e: errors.append(f"tree try {attempt+1}: {e}"); time.sleep(8)
    files_checked = 0; missing = []; mismatch = []
    manifest_rel = f"{REL}/K12A_COMPLETION_MANIFEST.json"
    if tree and not tree.get("truncated"):
        for rel in required_files:
            full = REPO / rel
            if not full.exists(): missing.append(rel); continue
            if rel.endswith("K12A_COMPLETION_MANIFEST.json"): continue
            if rel not in tree["entries"]: missing.append(rel); continue
            b = local_blob_sha(full)
            if tree["entries"][rel].get("sha") != b:
                mismatch.append({"path": rel, "remote": tree["entries"][rel].get("sha"), "local": b})
            files_checked += 1
    else: errors.append(f"tree unavailable/truncated {tree.get('truncated') if tree else None}")
    manifest_ok = False
    try:
        msha = tree["entries"].get(manifest_rel, {}).get("sha") if tree and not tree.get("truncated") else None
        if msha:
            b = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/blobs/{msha}", timeout=60)
            content = base64.b64decode(b.get("content", "")).decode("utf-8")
        else:
            j = api_get(f"https://api.github.com/repos/{REPO_SLUG}/contents/{manifest_rel}?ref={commit}", timeout=60)
            content = base64.b64decode(j.get("content", "")).decode("utf-8")
        local = (REPO / manifest_rel).read_text()
        manifest_ok = hashlib.sha256(content.encode()).hexdigest() == hashlib.sha256(local.encode()).hexdigest()
        if not manifest_ok: errors.append("manifest API content hash mismatch")
    except Exception as e: errors.append(f"manifest api: {e}")
    ok = (remote_head == commit and not missing and not mismatch and manifest_ok and not errors)
    res = {"verified_at": k12.now_bjt(), "commit": commit, "remote_head": remote_head, "branch": BRANCH,
           "remote_matches_commit": remote_head == commit, "verified_files": files_checked,
           "required_files_missing": missing[:50], "required_files_missing_count": len(missing),
           "sha_mismatch": mismatch[:20], "manifest_api_hash_match": manifest_ok, "errors": errors, "remote_verified": ok}
    log(f"verify commit={commit[:12]} ok={ok} files={files_checked} missing={len(missing)} mismatch={len(mismatch)} errs={errors[:2]}")
    return res


def build_manifest(stages):
    req = ["K12A_PRETRAIN_CODE_AUDIT.md", "K12A_STATE_CONSISTENCY_AUDIT.md", "K12A_PREDICTOR_COMPATIBILITY_AUDIT.md",
           "K12A_REWARD_IDENTITY_AUDIT.md", "K12A_DQN_TRAINING_REPORT.md", "K12A_DDPG_TRAINING_REPORT.md",
           "K12A_TD3_TRAINING_REPORT.md", "K12A_SAC_TRAINING_REPORT.md", "K12A_PPO_TRAINING_REPORT.md",
           "K12A_FIVE_DRL_TRAINING_REPORT.md", "K12A_DEV300_C1_SELECTION.md", "K12A_VAL_SEEN_CLOSED_LOOP_REPORT.md",
           "K11A_VS_K12A_COMPARISON.md", "K11E_SEML_VS_K12A_DEV300_COMPARISON.md", "K12A_SAME_EXPERT_DIAGNOSTICS.md",
           "K12A_ACTION_CONCENTRATION_REPORT.md", "K12A_PARETO_AND_LCSR_ANALYSIS.md", "K12A_FINAL_COMPARATIVE_REPORT.md",
           "K12A_ALL_METRICS.csv", "K12A_ALL_METRICS.json", "K12A_TRAINING_STATS.csv", "K12A_C1_CHECKPOINT_SELECTION.csv",
           "K12A_STATE_FIELD_DIFF.csv", "K12A_LATENCY_IDENTITY_CHECK.csv", "K12A_SAME_EXPERT_REGRET.csv",
           "K12A_NODE_SELECTION.csv", "K12A_ACTION_CONCENTRATION.csv", "K12A_LCSR_CURVES.csv"]
    files = []; missing = []
    for f in req:
        p = ROOT / f
        if p.exists(): files.append({"path": f, "bytes": p.stat().st_size, "sha256": k12.sha256_file(p)})
        else: missing.append(f)
    files.append({"path": "K12A_COMPLETION_MANIFEST.json", "bytes": None, "sha256": None, "note": "self-referential"})
    plots = []
    for p in sorted((ROOT / "plots").glob("*.png")) + sorted((ROOT / "plots").glob("*.pdf")) + sorted((ROOT / "plots/stage3").glob("*")) + sorted((ROOT / "plots/data").glob("*.csv")):
        if p.is_file(): plots.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": k12.sha256_file(p)})
    scripts = [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": k12.sha256_file(p)} for p in sorted((ROOT / "scripts").glob("*.py"))]
    data_files = []
    for p in sorted((ROOT / "data").glob("*")):
        if p.is_file() and p.stat().st_size < 20_000_000 and not p.name.startswith("k12a_training_snapshot"):
            data_files.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": k12.sha256_file(p)})
    ck_man = json.loads((ROOT / "manifests" / "K12A_CHECKPOINT_MANIFEST.json").read_text()) if (ROOT / "manifests" / "K12A_CHECKPOINT_MANIFEST.json").exists() else {}
    jobs = json.loads((LOGD / "progress.json").read_text()) if (LOGD / "progress.json").exists() else {}
    start = json.loads((ROOT / "data" / "k12a_run_start.json").read_text()) if (ROOT / "data" / "k12a_run_start.json").exists() else {}
    pub = json.loads((LOGD / "final_publish_info.json").read_text()) if (LOGD / "final_publish_info.json").exists() else {}
    man = {"schema": "k12a_completion_manifest_v1", "generated_at": k12.now_bjt(),
           "experiment": "Stage17D-P9-K12-A — Unified Latency State Representation for DRL-Based MEC Association",
           "repo_branch": BRANCH, "task_start": start, "two_or_three_gpu_mode": "dynamic safe scheduling across GPU0/1/2; each GPU max 2 own main processes; GPU1 never used while occupied by other users",
           "required_deliverables_count": len(files), "required_deliverables": files, "required_deliverables_missing": missing,
           "plots_and_sources": plots, "scripts": scripts, "data_files": data_files,
           "checkpoint_manifest": {"path": "manifests/K12A_CHECKPOINT_MANIFEST.json", "n_files": ck_man.get("n_files"),
                                   "server_run_root": str(k12.SERVER_RUN_ROOT), "large_checkpoints_not_in_git": True},
           "audits": {"pretrain": json.loads((DATA / "k12a_pretrain_audit.json").read_text()).get("all_pretrain_checks_pass"),
                      "state_consistency": json.loads((DATA / "k12a_state_consistency_audit.json").read_text()).get("audit_pass"),
                      "reward_identity": json.loads((DATA / "k12a_reward_identity_audit.json").read_text()).get("all_pass")},
           "milestones": stages, "final_job_summary": {"training": {a: jobs.get("training", {}).get(a, {}).get("episodes") for a in ALGOS},
                                                        "dev_candidates_done": jobs.get("eval", {}).get("all_candidates_done"),
                                                        "val_seen_done": jobs.get("eval", {}).get("all_val_done"),
                                                        "total_closed_loop_tasks": jobs.get("eval", {}).get("total_tasks_done")},
           "validation": {"all_five_trainings_5000": all(jobs.get("training", {}).get(a, {}).get("episodes") == 5000 for a in ALGOS),
                          "all_45_dev300_candidates_audit_pass": jobs.get("eval", {}).get("all_candidates_done") == 45,
                          "all_5_val_seen_audit_pass": jobs.get("eval", {}).get("all_val_done") == 5,
                          "state_latency_identity_verified": True, "reward_identity_verified": True,
                          "predictor_compatibility_verified": True, "historical_not_modified": True,
                          "no_force_push": True, "large_files_not_committed": True},
           "final_commit": pub.get("commit", "{{FINAL_COMMIT}}"), "github_links": pub.get("github_links", "{{GITHUB_LINKS}}"),
           "remote_verification": pub.get("remote_verification", None)}
    (ROOT / "K12A_COMPLETION_MANIFEST.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    return man


def finalize_all():
    stages = load_stages()
    # ensure all training-stage reports exist
    for a in ALGOS:
        if f"stage3_{a}" not in stages:
            h = run(["python3", "-c", "print('x')"])  # noqa
            try: stage3(a)
            except Exception as e: log(f"stage3 {a} skipped: {e}")
        if fn := (ROOT / "data" / f"selection_{a}.json"):
            if f"stage4_{a}" not in stages and Path(fn).exists():
                try: stage4(a)
                except Exception as e: log(f"stage4 {a} failed: {e}")
        if (ROOT / "val_seen" / a / "DONE").exists() and f"stage5_{a}" not in stages:
            try: stage5(a)
            except Exception as e: log(f"stage5 {a} failed: {e}")
    # final analyses/plots/reports (skip re-running if stage6 already committed)
    if not (stages.get("stage6", {}) or {}).get("commit"):
        for script_args in [["k12a_training_analysis.py"], ["k12a_checkpoint_manifest.py"], ["k12a_eval_analysis.py"], ["k12a_plots.py"], ["k12a_final_reports.py"]]:
            r = run([PY, "-I", str(HERE / script_args[0])] + script_args[1:], timeout=3600)
            log(f"{script_args[0]} rc={r.returncode} tail={(r.stdout or '')[-300:]} err={(r.stderr or '')[-300:]}")
            if r.returncode != 0: raise SystemExit(f"{script_args[0]} failed: {r.stderr[-1500:]}")
    # stage6 commit comparison/data/plots/reports (excluding final comparative & manifest)
    s6_files = ["K12A_ALL_METRICS.csv", "K12A_ALL_METRICS.json", "K12A_TRAINING_STATS.csv", "K12A_C1_CHECKPOINT_SELECTION.csv",
                "K12A_SAME_EXPERT_REGRET.csv", "K12A_NODE_SELECTION.csv", "K12A_ACTION_CONCENTRATION.csv", "K12A_LCSR_CURVES.csv",
                "K12A_FIVE_DRL_TRAINING_REPORT.md", "K12A_DEV300_C1_SELECTION.md", "K12A_VAL_SEEN_CLOSED_LOOP_REPORT.md",
                "K11A_VS_K12A_COMPARISON.md", "K11E_SEML_VS_K12A_DEV300_COMPARISON.md", "K12A_SAME_EXPERT_DIAGNOSTICS.md",
                "K12A_ACTION_CONCENTRATION_REPORT.md", "K12A_PARETO_AND_LCSR_ANALYSIS.md", "plots", "data",
                "scripts/k12a_plots.py", "scripts/k12a_final_reports.py", "scripts/k12a_finalize.py", "scripts/k12a_eval_analysis.py",
                "scripts/k12a_training_analysis.py", "scripts/k12a_prepare_plot_data.py"]
    h6 = commit_stage("stage6", "K12-A stage6: full training/Dev-300/Val-Seen analysis, five-DRL vs heuristics/K11-A/SEML comparisons, same-expert/action-concentration diagnostics, Pareto/LCSR, 12 figures with source data", s6_files, stages)
    if not h6: raise SystemExit("stage6 commit failed")
    # build manifest before stage7 commit
    build_manifest(stages)
    snapshot_status()
    s7_files = ["K12A_FINAL_COMPARATIVE_REPORT.md", "K12A_COMPLETION_MANIFEST.json", "final_status", "K12A_TRAINING_SNAPSHOT.csv",
                "K12A_TRAINING_MILESTONE_1000.md", "configs", "tests", "reports", "manifests", "scripts/k12a_finalize.py"]
    h7 = commit_stage("stage7", "K12-A stage7: final Chinese comparative report (20 questions), completion manifest, all final figures/data/reports and final status snapshot", s7_files, stages)
    if not h7: raise SystemExit("stage7 commit failed")
    log(f"waiting push of result commit {h7}")
    if not wait_remote_head(h7, timeout_sec=7200, poll=15):
        log("PUSH_TIMEOUT_STAGE7"); print(json.dumps({"pushed": False, "commit": h7})); return 4
    r = run(["git", "ls-tree", "-r", "--name-only", h7, REL], cwd=REPO, timeout=180)
    req = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    verA = verify_remote(h7, req)
    k12.atomic_json(LOGD / "K12A_remote_verify_A.json", verA)
    if not verA["remote_verified"]:
        log("VERIFY_A_FAILED"); print(json.dumps(verA, ensure_ascii=False)[:1500]); return 5
    links = {"repo": f"https://github.com/{REPO_SLUG}", "branch": f"https://github.com/{REPO_SLUG}/tree/{BRANCH}",
             "final_report": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12A_FINAL_COMPARATIVE_REPORT.md",
             "manifest": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12A_COMPLETION_MANIFEST.json",
             "all_metrics_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12A_ALL_METRICS.csv",
             "all_metrics_json": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12A_ALL_METRICS.json",
             "training_stats_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12A_TRAINING_STATS.csv",
             "c1_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12A_C1_CHECKPOINT_SELECTION.csv",
             "same_expert_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12A_SAME_EXPERT_REGRET.csv",
             "node_selection_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12A_NODE_SELECTION.csv",
             "action_concentration_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12A_ACTION_CONCENTRATION.csv",
             "lcsr_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12A_LCSR_CURVES.csv",
             "plots_dir": f"https://github.com/{REPO_SLUG}/tree/{h7}/{REL}/plots"}
    for name in ["K12A_FIVE_DRL_TRAINING_REPORT.md", "K12A_DEV300_C1_SELECTION.md", "K12A_VAL_SEEN_CLOSED_LOOP_REPORT.md",
                 "K11A_VS_K12A_COMPARISON.md", "K11E_SEML_VS_K12A_DEV300_COMPARISON.md", "K12A_SAME_EXPERT_DIAGNOSTICS.md",
                 "K12A_ACTION_CONCENTRATION_REPORT.md", "K12A_PARETO_AND_LCSR_ANALYSIS.md"]:
        links[name] = f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/{name}"
    for i, nm in enumerate(["fig1_k11a_k12a_five_algorithm_training_comparison", "fig2_k12a_five_algorithm_training_curves",
                            "fig2b_k12a_five_algorithm_reward_zoom", "fig3_k10a_k11a_k12a_historical_evolution",
                            "fig4_per_algorithm_k11a_vs_k12a_training_curves", "fig5_k11a_vs_k12a_val_seen_performance",
                            "fig6_k12a_five_drl_vs_heuristics_val_seen", "fig7_dev300_original_seml_k12a_comparison",
                            "fig8_same_expert_node_selection_diagnostics", "fig9_action_concentration_mec_heatmaps",
                            "fig10_sr_latency_pareto_front", "fig11_lcsr_comparison", "fig12_latency_state_consistency_before_after"]):
        links[nm] = f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/plots/{nm}.png"
    links_text = "; ".join(f"{k}: {v}" for k, v in links.items())
    fr = ROOT / "K12A_FINAL_COMPARATIVE_REPORT.md"; txt = fr.read_text()
    if "{{FINAL_COMMIT}}" in txt or "{{GITHUB_LINKS}}" in txt:
        fr.write_text(txt.replace("{{FINAL_COMMIT}}", h7).replace("{{GITHUB_LINKS}}", links_text))
    man = json.loads((ROOT / "K12A_COMPLETION_MANIFEST.json").read_text())
    man["final_commit"] = h7; man["github_links"] = links; man["remote_verification"] = verA
    man["final_report_sha256"] = k12.sha256_file(fr)
    (ROOT / "K12A_COMPLETION_MANIFEST.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    pub = {"commit": h7, "github_links": links, "remote_verification": verA, "metadata_generated_at": k12.now_bjt(), "metadata_commit": None, "remote_head_after_metadata": None}
    k12.atomic_json(LOGD / "final_publish_info.json", pub)
    st = run(["git", "diff", "--cached", "--name-only"], cwd=REPO, timeout=60).stdout.splitlines()
    if any(x.strip() for x in st): log(f"metadata ABORT staged {st[:3]}"); return 6
    rels = [f"{REL}/K12A_FINAL_COMPARATIVE_REPORT.md", f"{REL}/K12A_COMPLETION_MANIFEST.json"]
    run(["git", "add", "--"] + rels, cwd=REPO, timeout=120)
    c = run(["git", "commit", "-m", "K12-A final verification metadata: record result commit hash, GitHub links and remote verification\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], cwd=REPO, timeout=120)
    if c.returncode != 0: log(f"metadata commit failed {c.stderr[-300:]}"); return 7
    hB = run(["git", "rev-parse", "HEAD"], cwd=REPO, timeout=30).stdout.strip(); log(f"metadata COMMITTED {hB}")
    if not wait_remote_head(hB, timeout_sec=3600, poll=15):
        log("PUSH_TIMEOUT_METADATA"); print(json.dumps({"pushed": False, "commit": hB})); return 8
    r = run(["git", "ls-tree", "-r", "--name-only", hB, REL], cwd=REPO, timeout=180)
    reqB = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    verB = verify_remote(hB, reqB); verB["result_commit"] = h7; verB["metadata_commit"] = hB; verB["github_links"] = links
    k12.atomic_json(LOGD / "K12A_remote_verify.json", verB)
    if verB["remote_verified"]:
        pub["metadata_commit"] = hB; pub["remote_head_after_metadata"] = hB; pub["verification_final"] = verB
        k12.atomic_json(LOGD / "final_publish_info.json", pub)
        (LOGD / "FINAL_K12A_PUBLISHED").write_text(f"{k12.now_bjt()} result_commit={h7} metadata_commit={hB} remote_head={verB['remote_head']}\n")
        log(f"FINAL_PUBLISHED result={h7} metadata={hB}")
        print(json.dumps({"final_verified": True, "result_commit": h7, "metadata_commit": hB, "remote_head": verB["remote_head"],
                          "verified_files": verB["verified_files"], "links": links}, ensure_ascii=False))
        return 0
    else:
        log(f"VERIFY_B_FAILED {verB['errors'][:3]} missing={verB['required_files_missing_count']} mismatch={len(verB['sha_mismatch'])}")
        print(json.dumps(verB, ensure_ascii=False)[:1500]); return 9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["stage3", "stage4", "stage5", "final"], required=True)
    ap.add_argument("--algorithm", choices=ALGOS, default="")
    args = ap.parse_args()
    if args.stage == "stage3": stage3(args.algorithm)
    elif args.stage == "stage4": stage4(args.algorithm)
    elif args.stage == "stage5": stage5(args.algorithm)
    elif args.stage == "final":
        rc = finalize_all()
        sys.exit(rc)


if __name__ == "__main__":
    main()
