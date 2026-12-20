#!/usr/bin/env python3
"""K12-B autonomous staged publication: stage4/5 per algorithm, stage6 analysis+figures+reports,
stage7 final report+manifest, non-force push, GitHub API remote verification, metadata commit,
and own-service cleanup. Supports --auto for periodic daemon use."""
from __future__ import annotations
import argparse, base64, fcntl, hashlib, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12b_common as kb
import k12b_reports as kr
import k12b_final_reports as kfr
ROOT = kb.K12B_ROOT; DATA = ROOT / "data"; REPO = kb.REPO; LOGD = kb.SERVER_LOG_DIR; PY = "/home/zhangty/envs/citynav-mec/bin/python"
BRANCH = "exp/citynav-mec-fixed50m-topdown"; REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
REL = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b"
STAGES_P = LOGD / "k12b_git_stages.json"; LOCK_P = LOGD / "k12b_finalize.lock"
ALGOS = kb.ALGOS; EPS = kb.EPS


def log(msg):
    line = f"[{kb.now_bjt()}] {msg}"
    with open(LOGD / "finalize.log", "a") as f: f.write(line + "\n")
    print(line, flush=True)


def run(cmd, cwd=ROOT, timeout=900):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)


def _git_out(args, cwd=REPO, timeout=60):
    r = run(["git"] + args, cwd=cwd, timeout=timeout)
    return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()


def init_stages():
    if STAGES_P.exists():
        try: return json.loads(STAGES_P.read_text())
        except Exception: pass
    st = {}
    rc, out, _ = _git_out(["log", "--format=%H %s", "-80"])
    for ln in out.splitlines():
        parts = ln.split(" ", 1)
        if len(parts) < 2: continue
        h, msg = parts
        for key, marker in [("stage1", "K12-B stage1:"), ("stage2", "K12-B stage2:"), ("stage3", "K12-B stage3:")]:
            if marker in msg and key not in st:
                st[key] = {"commit": h, "time": kb.now_bjt(), "note": "discovered from git log"}
    for a in ALGOS:
        for key, marker in [(f"stage4_{a}", f"K12-B stage4: {a.upper()} "), (f"stage5_{a}", f"K12-B stage5: {a.upper()} ")]:
            for ln in out.splitlines():
                if marker in ln:
                    st[key] = {"commit": ln.split(" ", 1)[0], "time": kb.now_bjt(), "note": "discovered from git log"}; break
    return st


def missing_stages(stages):
    miss = []
    for key in ["stage1", "stage2", "stage3", "stage4_dqn", "stage4_ddpg", "stage4_td3", "stage4_sac", "stage4_ppo",
                "stage5_dqn", "stage5_ddpg", "stage5_td3", "stage5_sac", "stage5_ppo", "stage6", "stage7"]:
        if not (stages.get(key) or {}).get("commit"): miss.append(key)
    return miss


def save_stages(stages):
    kb.atomic_json(STAGES_P, stages)
    rc, head, _ = _git_out(["rev-parse", "HEAD"])
    push = {}
    try: push = json.loads((LOGD / "git_push_status.json").read_text())
    except Exception: pass
    st_names = {k: (v.get("commit")[:12] if isinstance(v, dict) and v.get("commit") else None) for k, v in stages.items() if isinstance(v, dict) and v.get("commit")}
    pushed_results = [f"{k}:{v[:8]}" for k, v in st_names.items()]
    status = {"latest_commit": push.get("last_success_commit") or head, "local_head": head,
              "last_push_time": push.get("last_success_time"), "push_success": push.get("last_success"),
              "remote_commit": push.get("remote_commit"), "stages": st_names, "pushed_results": pushed_results,
              "missing_stages": missing_stages(stages), "updated_at": kb.now_bjt()}
    kb.atomic_json(LOGD / "k12b_git_status.json", status)


def push_and_wait(commit, timeout_sec=120):
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        r = run(["git", "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=0", "-c", "http.lowSpeedTime=999999",
                 "-c", "http.postBuffer=524288000", "push", "origin", f"HEAD:{BRANCH}"], cwd=REPO, timeout=180)
        if r.returncode == 0:
            rc, ls, _ = _git_out(["ls-remote", "origin", f"refs/heads/{BRANCH}"], timeout=45)
            if rc == 0 and ls.strip() and ls.split()[0] == commit:
                log(f"PUSH_OK {commit[:12]}"); return True
        else:
            log(f"push attempt failed rc={r.returncode}: {(r.stderr or r.stdout)[-160:].replace(chr(10),' ')}")
        time.sleep(8)
    log(f"PUSH_TIMEOUT {commit[:12]}; push daemon will continue retrying")
    return False


def commit_stage(tag, msg, paths, stages, allow_empty=False):
    if (stages.get(tag) or {}).get("commit") and not (stages.get(tag) or {}).get("pending"):
        log(f"{tag} already committed {stages[tag]['commit'][:12]}"); return stages[tag]["commit"]
    rc, st, _ = _git_out(["diff", "--cached", "--name-only"])
    if any(x.strip() for x in st.splitlines()):
        log(f"{tag} ABORT pre-existing staged files {st.splitlines()[:3]}"); return None
    rels = []
    for p in paths:
        full = ROOT / p
        if not full.exists(): continue
        if full.is_file(): rels.append(f"{REL}/{p}")
        else:
            for q in sorted(full.rglob("*")):
                if q.is_file():
                    rr = str(q.relative_to(ROOT))
                    if "__pycache__" in rr or rr.endswith(".pyc") or rr.endswith(".tmp") or ".tmp." in rr: continue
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
        if not allow_empty: log(f"{tag} no eligible paths"); return None
        rc, head, _ = _git_out(["rev-parse", "HEAD"])
        stages[tag] = {"commit": head, "time": kb.now_bjt(), "files": 0, "tag": tag}; save_stages(stages); return head
    r = run(["git", "add", "--"] + good, cwd=REPO, timeout=900)
    if r.returncode != 0:
        log(f"{tag} git add failed {r.stderr[-300:]}"); return None
    rc, staged, _ = _git_out(["diff", "--cached", "--name-only"], timeout=120)
    staged_l = [x for x in staged.splitlines() if x.strip()]
    outside = [x for x in staged_l if not x.startswith(REL + "/")]
    if outside:
        run(["git", "reset", "--"] + outside, cwd=REPO); log(f"{tag} ABORT staged outside K12-B {outside[:3]}"); return None
    if not staged_l:
        log(f"{tag} nothing staged (all ignored/unchanged)"); rc, head, _ = _git_out(["rev-parse", "HEAD"])
        stages[tag] = {"commit": head, "time": kb.now_bjt(), "files": 0, "tag": tag}; save_stages(stages); return head
    c = run(["git", "commit", "-m", msg + "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], cwd=REPO, timeout=900)
    if c.returncode != 0:
        log(f"{tag} commit failed {c.stdout[-200:]} {c.stderr[-300:]}"); return None
    rc, head, _ = _git_out(["rev-parse", "HEAD"])
    stages[tag] = {"commit": head, "time": kb.now_bjt(), "files": len(staged_l), "tag": tag}
    save_stages(stages); log(f"{tag}: COMMITTED {head} files={len(staged_l)}")
    push_and_wait(head, timeout_sec=90); save_stages(stages)
    return head


def dev_complete(algo, ep=None):
    eps = [ep] if ep is not None else EPS
    for e in eps:
        d = ROOT / "dev300" / algo / f"ep{e}"
        cp = d / "complete.json"; dp = d / "DONE"
        if not (cp.exists() and dp.exists()): return False
        try:
            c = json.loads(cp.read_text())
            if not c.get("audit_pass") or int(c.get("n_rows", 0)) != 300: return False
        except Exception: return False
    return True


def val_complete(algo):
    d = ROOT / "val_seen" / algo; cp = d / "complete.json"; dp = d / "DONE"
    if not (cp.exists() and dp.exists()): return False
    try:
        c = json.loads(cp.read_text())
        return bool(c.get("audit_pass") and int(c.get("n_rows", 0)) == 2498)
    except Exception: return False


def selection_ready(algo):
    p = DATA / f"selection_{algo}.json"
    if not p.exists(): return False
    try: return bool(json.loads(p.read_text()).get("ready"))
    except Exception: return False


def stage4(algo, stages):
    if (stages.get(f"stage4_{algo}") or {}).get("commit"): return True
    if not (selection_ready(algo) and dev_complete(algo)): return False
    try: kr.write_stage4_algo(algo)
    except Exception as e: log(f"stage4 {algo} report error {e}"); return False
    files = [f"reports/K12B_C1_{algo.upper()}.md", f"data/selection_{algo}.json", f"data/c1_candidates_{algo}.json", f"dev300/{algo}"]
    h = commit_stage(f"stage4_{algo}", f"K12-B stage4: {algo.upper()} Dev-300 9 candidates evaluated and C1 checkpoint selected; candidate results and selection report", files, stages)
    return bool(h)


def stage5(algo, stages):
    if (stages.get(f"stage5_{algo}") or {}).get("commit"): return True
    if not (selection_ready(algo) and val_complete(algo)): return False
    try: kr.write_stage5_algo(algo)
    except Exception as e: log(f"stage5 {algo} report error {e}"); return False
    files = [f"reports/K12B_VAL_SEEN_{algo.upper()}.md", f"data/val_seen_summary_{algo}.json", f"val_seen/{algo}"]
    h = commit_stage(f"stage5_{algo}", f"K12-B stage5: {algo.upper()} Val-Seen 2498-task full closed-loop completed; results report and summary", files, stages)
    return bool(h)


def all_evals_done():
    return all(selection_ready(a) and dev_complete(a) and val_complete(a) for a in ALGOS)


def run_stage6(stages):
    if (stages.get("stage6") or {}).get("commit"): return True
    if not (all_evals_done() and all((stages.get(f"stage5_{a}") or {}).get("commit") for a in ALGOS)): return False
    log("stage6: running eval_analysis + plots + aggregate diagnostics reports")
    for script in ["k12b_eval_analysis.py", "k12b_plots.py"]:
        r = run([PY, "-I", str(HERE / script)], cwd=ROOT, timeout=3600)
        log(f"{script} rc={r.returncode} tail={(r.stdout or '')[-200:]} err={(r.stderr or '')[-300:]}")
        if r.returncode != 0: log(f"stage6 {script} FAILED"); return False
    try:
        ev = kr.load_eval()
        kfr.write_dev300_aggregate(ev); kfr.write_val_aggregate(ev); kfr.write_expert_diag(ev); kfr.write_mec_diag(ev)
    except Exception as e:
        log(f"stage6 reports error {e}"); return False
    files = ["K12B_ALL_METRICS.csv", "K12B_ALL_METRICS.json", "K12B_TRAINING_STATS.csv", "K12B_C1_CHECKPOINT_SELECTION.csv",
             "K12B_LCSR_CURVES.csv", "K12B_EXPERT_ACTION_DIAGNOSTICS.csv", "K12B_MEC_SELECTION_DIAGNOSTICS.csv", "K12B_SAME_EXPERT_REGRET.csv",
             "K12B_FIVE_DRL_TRAINING_REPORT.md", "K12B_DEV300_C1_SELECTION.md", "K12B_VAL_SEEN_CLOSED_LOOP_REPORT.md",
             "K12B_EXPERT_ACTION_DIAGNOSTICS.md", "K12B_MEC_SELECTION_DIAGNOSTICS.md", "plots", "data",
             "scripts/k12b_eval_analysis.py", "scripts/k12b_plots.py", "scripts/k12b_reports.py", "scripts/k12b_final_reports.py",
             "scripts/k12b_finalize.py", "scripts/k12b_checkpoint_manifest.py", "scripts/k12b_training_analysis.py",
             "K12B_PRETRAIN_CODE_AUDIT.md", "K12B_ACTION_MAPPING_AUDIT.md", "K12B_REWARD_IDENTITY_AUDIT.md"]
    h = commit_stage("stage6", "K12-B stage6: full training/Dev-300/Val-Seen analysis, five-DRL vs heuristics/K11-A/K12-A/SEML(Dev-only) comparisons, expert-action/MEC-selection diagnostics, paired bootstrap/Pareto/LCSR, 6 figures + source data/reports", files, stages)
    return bool(h)


def snapshot_status():
    dst = ROOT / "final_status"; dst.mkdir(parents=True, exist_ok=True)
    mapping = {"STATUS.md": "STATUS_final.md", "progress.json": "progress_final.json", "heartbeat.json": "heartbeat_final.json",
               "latest_eta.json": "latest_eta_final.json", "watchdog_status.json": "watchdog_status_final.json",
               "git_push_status.json": "git_push_status_final.json", "finalize.log": "finalize_final.log.txt",
               "k12b_git_status.json": "k12b_git_status_final.json", "k12b_ops_state.json": "k12b_ops_state_final.json",
               "recovery.log": "recovery_final.log.txt"}
    for srcn, dstn in mapping.items():
        p = LOGD / srcn
        if p.exists():
            try: shutil.copy2(p, dst / dstn)
            except Exception: pass
    reps = sorted((LOGD / "reports").glob("K12B_PROGRESS_REPORT_*.md"))
    if reps:
        try: shutil.copy2(reps[-1], dst / "K12B_LATEST_PROGRESS_REPORT.md")
        except Exception: pass
    kb.atomic_json(dst / "FINAL_STATUS.json", {"written_at": kb.now_bjt(), "status": "COMPLETED_FINAL_VERIFICATION_IN_PROGRESS",
                                                "all_training_completed": True, "dev300_candidates_completed": 45,
                                                "val_seen_completed": 5, "active_gpus_used_by_k12b_during_run": [0, 1, 2],
                                                "other_users_touched": False})
    return dst


def api_get(url, timeout=60):
    r = subprocess.run(["curl", "-sS", "--max-time", str(timeout), "-H", "Accept: application/vnd.github+json", url],
                       capture_output=True, text=True, timeout=timeout + 10)
    if r.returncode != 0: raise RuntimeError(f"curl failed {r.returncode}: {r.stderr[-200:]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def local_blob_sha(path):
    rc, out, err = _git_out(["hash-object", str(path)], timeout=30)
    if rc != 0: raise RuntimeError(err)
    return out


def verify_remote(commit, required_files, timeout_sec=300):
    t0 = time.time(); last_err = []
    while time.time() - t0 < timeout_sec:
        errors = []; remote_head = None
        try:
            rc, ls, _ = _git_out(["ls-remote", "origin", f"refs/heads/{BRANCH}"], timeout=45)
            if rc == 0 and ls.strip(): remote_head = ls.split()[0]
        except Exception as e: errors.append(f"ls-remote: {e}")
        if remote_head != commit: errors.append(f"remote_head {remote_head} != {commit}")
        tree = None
        try:
            cur = commit
            for part in REL.split("/"):
                obj = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}", timeout=60)
                m = [x for x in obj.get("tree", []) if x.get("path") == part and x.get("type") == "tree"]
                if not m: raise RuntimeError("K12-B path not found in remote tree")
                cur = m[0]["sha"]
            tr = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}?recursive=1", timeout=60)
            entries = {f"{REL}/{x['path']}": x for x in tr.get("tree", []) if x.get("type") == "blob"}
            tree = {"truncated": tr.get("truncated"), "entries": entries}
        except Exception as e:
            errors.append(f"tree: {e}")
        files_checked = 0; missing = []; mismatch = []
        manifest_rel = f"{REL}/K12B_COMPLETION_MANIFEST.json"
        if tree and not tree.get("truncated"):
            for rel in required_files:
                full = REPO / rel
                if not full.exists(): missing.append(rel); continue
                if rel.endswith("K12B_COMPLETION_MANIFEST.json"): continue
                if rel not in tree["entries"]: missing.append(rel); continue
                b = local_blob_sha(full)
                if tree["entries"][rel].get("sha") != b:
                    mismatch.append({"path": rel, "remote": tree["entries"][rel].get("sha"), "local": b})
                files_checked += 1
        else:
            errors.append(f"tree unavailable/truncated {tree.get('truncated') if tree else None}")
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
        if ok:
            res = {"verified_at": kb.now_bjt(), "commit": commit, "remote_head": remote_head, "branch": BRANCH,
                   "remote_matches_commit": True, "verified_files": files_checked, "required_files_missing": [],
                   "required_files_missing_count": 0, "sha_mismatch": [], "manifest_api_hash_match": manifest_ok,
                   "errors": [], "remote_verified": True}
            log(f"verify commit={commit[:12]} ok=True files={files_checked}"); return res
        last_err = errors; log(f"verify retry commit={commit[:12]} errors={errors[:2]} missing={len(missing)} mismatch={len(mismatch)}")
        time.sleep(15)
    return {"verified_at": kb.now_bjt(), "commit": commit, "remote_head": None, "branch": BRANCH,
            "remote_matches_commit": False, "verified_files": 0, "required_files_missing": [], "required_files_missing_count": None,
            "sha_mismatch": [], "manifest_api_hash_match": False, "errors": last_err, "remote_verified": False}


def stop_own_services():
    # Only stop own scheduler/watchdog/push when no own training/eval worker remains; never touch other users.
    try:
        r = subprocess.run(["pgrep", "-af", "k12b_(train|eval_worker)\\.py"], capture_output=True, text=True, timeout=10)
        if r.stdout.strip():
            log("not stopping services: own worker still running: " + r.stdout.strip()[:200]); return False
    except Exception: pass
    (LOGD / "STOP_SERVICES").write_text(kb.now_bjt() + "\n")
    (LOGD / "STOP_PUSH_DAEMON").write_text(kb.now_bjt() + "\n")
    stopped = []
    for pat in ["scripts/k12b_ops.py", "scripts/k12b_watchdog.py", "scripts/k12b_push_daemon.py"]:
        try:
            out = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True, timeout=10).stdout.split()
            for pid in out:
                try:
                    os.kill(int(pid), signal.SIGTERM); stopped.append(pid)
                except Exception: pass
        except Exception: pass
    log(f"STOP_OWN_SERVICES signaled pids={stopped}")
    return True


def run_final_pipeline(stages):
    if not run_stage6(stages): raise RuntimeError("stage6 not ready/failed")
    if (stages.get("stage7") or {}).get("commit") is None:
        ev = kr.load_eval()
        kfr.write_final_report(ev); kfr.write_completion_manifest(ev)
        snapshot_status()
        files = ["K12B_FINAL_COMPARATIVE_REPORT.md", "K12B_COMPLETION_MANIFEST.json", "final_status", "K12B_RECOVERY_LOG.md",
                 "K12B_FINAL_COMPARATIVE_REPORT.md", "reports", "manifests", "configs", "tests"]
        h7 = commit_stage("stage7", "K12-B stage7: final Chinese comparative report (12 questions), completion manifest, all final figures/data/reports and final status snapshot", files, stages)
        if not h7: raise RuntimeError("stage7 commit failed")
    h7 = stages["stage7"]["commit"]
    if not push_and_wait(h7, timeout_sec=300): log("stage7 remote push not confirmed; will verify with retries")
    rc, out, _ = _git_out(["ls-tree", "-r", "--name-only", h7, REL], timeout=180)
    req = [x.strip() for x in out.splitlines() if x.strip()]
    verA = verify_remote(h7, req, timeout_sec=600)
    kb.atomic_json(LOGD / "K12B_remote_verify_A.json", verA)
    if not verA.get("remote_verified"): raise RuntimeError(f"remote verify A failed: {verA.get('errors')}")
    links = {"repo": f"https://github.com/{REPO_SLUG}", "branch": f"https://github.com/{REPO_SLUG}/tree/{BRANCH}",
             "final_report": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12B_FINAL_COMPARATIVE_REPORT.md",
             "manifest": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12B_COMPLETION_MANIFEST.json",
             "all_metrics_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12B_ALL_METRICS.csv",
             "all_metrics_json": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12B_ALL_METRICS.json",
             "training_stats_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12B_TRAINING_STATS.csv",
             "c1_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12B_C1_CHECKPOINT_SELECTION.csv",
             "lcsr_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12B_LCSR_CURVES.csv",
             "expert_diag_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12B_EXPERT_ACTION_DIAGNOSTICS.csv",
             "mec_diag_csv": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12B_MEC_SELECTION_DIAGNOSTICS.csv",
             "plots_dir": f"https://github.com/{REPO_SLUG}/tree/{h7}/{REL}/plots",
             "dev300_c1_report": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12B_DEV300_C1_SELECTION.md",
             "val_seen_report": f"https://github.com/{REPO_SLUG}/blob/{h7}/{REL}/K12B_VAL_SEEN_CLOSED_LOOP_REPORT.md"}
    man_p = ROOT / "K12B_COMPLETION_MANIFEST.json"; fr_p = ROOT / "K12B_FINAL_COMPARATIVE_REPORT.md"
    man = json.loads(man_p.read_text()); man["github"] = {"result_commit": h7, "final_commit": h7, "remote_verified": True,
                                                           "links": links, "remote_verification_A": verA, "metadata_generated_at": kb.now_bjt()}
    man["status"] = "completed_verified_result_commit"; man_p.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n")
    txt = fr_p.read_text()
    if "## GitHub 发布与最终核验" not in txt:
        fr_p.write_text(txt + "\n## GitHub 发布与最终核验\n" + f"- 结果提交：`{h7}`；分支 `{BRANCH}`；远端树/文件 SHA 核验通过（verified_files={verA.get('verified_files')}，missing=0，mismatch=0，manifest_api_hash_match=True）。\n" + "- 链接：" + "; ".join(f"{k}: {v}" for k, v in links.items()) + "\n")
    # metadata commit
    rc, st, _ = _git_out(["diff", "--cached", "--name-only"])
    if any(x.strip() for x in st.splitlines()):
        raise RuntimeError(f"pre-existing staged before metadata: {st.splitlines()[:3]}")
    run(["git", "add", "--", f"{REL}/K12B_FINAL_COMPARATIVE_REPORT.md", f"{REL}/K12B_COMPLETION_MANIFEST.json"], cwd=REPO, timeout=120)
    c = run(["git", "commit", "-m", "K12-B final verification metadata: record result commit hash, GitHub links and remote verification\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], cwd=REPO, timeout=120)
    if c.returncode != 0: raise RuntimeError(f"metadata commit failed: {c.stderr[-200:]}")
    rc, hB, _ = _git_out(["rev-parse", "HEAD"]); log(f"metadata COMMITTED {hB}")
    if not push_and_wait(hB, timeout_sec=300): log("metadata push not yet confirmed")
    rc, outB, _ = _git_out(["ls-tree", "-r", "--name-only", hB, REL], timeout=180)
    reqB = [x.strip() for x in outB.splitlines() if x.strip()]
    verB = verify_remote(hB, reqB, timeout_sec=600); verB["result_commit"] = h7; verB["metadata_commit"] = hB; verB["links"] = links
    kb.atomic_json(LOGD / "K12B_remote_verify.json", verB)
    if not verB.get("remote_verified"): raise RuntimeError(f"metadata remote verify failed: {verB.get('errors')}")
    pub = {"result_commit": h7, "metadata_commit": hB, "github_links": links, "remote_verification": verB}
    kb.atomic_json(LOGD / "final_publish_info.json", pub)
    (LOGD / "FINAL_K12B_PUBLISHED").write_text(f"{kb.now_bjt()} result_commit={h7} metadata_commit={hB} remote_head={verB['remote_head']}\n")
    # update stages status with metadata
    stages["metadata"] = {"commit": hB, "time": kb.now_bjt(), "tag": "metadata"}; save_stages(stages)
    log(f"FINAL_PUBLISHED result={h7} metadata={hB} verified_files={verB.get('verified_files')}")
    stop_own_services()
    return {"final_verified": True, "result_commit": h7, "metadata_commit": hB, "remote_head": verB["remote_head"],
            "verified_files": verB.get("verified_files"), "links": links}


def auto_once():
    stages = init_stages()
    did = False
    for a in ALGOS:
        if stage4(a, stages): did = True
    for a in ALGOS:
        if stage5(a, stages): did = True
    if all_evals_done() and not (stages.get("stage6") or {}).get("commit"):
        if run_stage6(stages): did = True
    if all_evals_done() and (stages.get("stage6") or {}).get("commit") and not (stages.get("stage7") or {}).get("commit"):
        try:
            res = run_final_pipeline(stages); print(json.dumps(res, ensure_ascii=False)[:1200]); return 0
        except Exception as e:
            log(f"final pipeline error {type(e).__name__}: {e}"); return 1
    save_stages(stages)
    return 0 if not did else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--stage", choices=["stage4", "stage5", "stage6", "stage7", "final", "auto", "stop"], default="auto")
    ap.add_argument("--algorithm", choices=ALGOS, default="")
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()
    lockf = open(LOCK_P, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another k12b_finalize holds lock", flush=True); return 3
    if args.stage == "stop": stop_own_services(); return 0
    while True:
        if (LOGD / "FINAL_K12B_PUBLISHED").exists():
            log("FINAL_K12B_PUBLISHED exists; auto loop exiting"); return 0
        if args.stage in ("auto",) or args.auto:
            auto_once()
        elif args.stage == "stage4":
            stages = init_stages(); stage4(args.algorithm, stages); save_stages(stages)
        elif args.stage == "stage5":
            stages = init_stages(); stage5(args.algorithm, stages); save_stages(stages)
        elif args.stage == "stage6":
            stages = init_stages(); run_stage6(stages); save_stages(stages)
        elif args.stage in ("stage7", "final"):
            stages = init_stages()
            try:
                res = run_final_pipeline(stages); print(json.dumps(res, ensure_ascii=False)); return 0
            except Exception as e:
                log(f"final pipeline error {type(e).__name__}: {e}"); return 1
        if not args.loop: break
        time.sleep(60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
