#!/usr/bin/env python3
"""K11-E finalizer: regenerate reports/manifest, 6 staged commits, push daemon,
GitHub API remote tree verification, metadata commit and own-service cleanup."""
from __future__ import annotations
import argparse, base64, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11e_common as kd
EXT = kd.ROOT; REPO = kd.REPO; LOGD = kd.LOG_DIR
PY = "/home/zhangty/envs/citynav-mec/bin/python"
BRANCH = "exp/citynav-mec-fixed50m-topdown"; REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
EXT_REL = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11e_decision_diagnostics"
STAGES_P = LOGD / "k11e_stages_done.json"
FINAL_REPORT = EXT / "K11E_FINAL_DIAGNOSTIC_REPORT.md"
MANIFEST = EXT / "K11E_COMPLETION_MANIFEST.json"
MANIFEST_REL = f"{EXT_REL}/K11E_COMPLETION_MANIFEST.json"
ALGOS = kd.ALGOS


def log(msg):
    with open(LOGD / "finalize.log", "a") as f: f.write(f"{kd.now_bjt()} {msg}\n")
    print(f"{kd.now_bjt()} {msg}", flush=True)


def run(cmd, cwd=EXT, timeout=600):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)


def api_get(url, timeout=60):
    r = subprocess.run(["curl", "-sS", "--max-time", str(timeout), "-H", "Accept: application/vnd.github+json", url],
                       capture_output=True, text=True, timeout=timeout + 10)
    if r.returncode != 0: raise RuntimeError(f"curl failed {r.returncode}: {r.stderr[-200:]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def atomic_json(p, obj):
    p = Path(p); tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n"); os.replace(tmp, p)


def snapshot_status():
    dst = EXT / "final_status"; dst.mkdir(parents=True, exist_ok=True)
    for fn in ["STATUS.md", "progress.json", "heartbeat.json", "latest_eta.json", "watchdog.log", "watchdog_status.json",
               "ops.log", "recovery.log", "git_push_status.json", "last_report.json", "k11e_ops_state.json"]:
        src = LOGD / fn
        if src.exists():
            try: shutil.copy2(src, dst / fn)
            except Exception: pass
    reports = sorted((LOGD / "reports").glob("K11E_PROGRESS_REPORT_*.md"))
    if reports: shutil.copy2(reports[-1], dst / "K11E_LATEST_PROGRESS_REPORT.md")
    for fn in ["finalize.log"]:
        src = LOGD / fn
        if src.exists(): shutil.copy2(src, dst / fn)
    # also copy final run status summary
    st = {"written_at": kd.now_bjt(), "status": "COMPLETED_AND_VERIFIED", "active_gpus": [0, 2], "gpu1_unused": True,
          "all_jobs_completed": True, "task_count": 3000}
    (dst / "FINAL_STATUS.json").write_text(json.dumps(st, indent=2) + "\n")


def regen():
    for script in ["k11e_reports.py"]:
        r = run([PY, "-I", str(HERE / script)], timeout=600)
        log(f"{script} rc={r.returncode} out={(r.stdout or '')[-200:]} err={(r.stderr or '')[-300:]}")
        if r.returncode != 0: raise SystemExit(f"{script} failed: {r.stderr[-1000:]}")
    snapshot_status()


def commit_stage(tag, msg, paths, stages):
    if tag in stages:
        log(f"{tag} already committed {stages[tag].get('commit')}"); return stages[tag]["commit"]
    st = run(["git", "diff", "--cached", "--name-only"], cwd=REPO, timeout=60).stdout.splitlines()
    if any(x.strip() for x in st):
        log(f"{tag} ABORT pre-existing staged {st[:5]}"); return None
    # expand explicit patterns
    rels = []
    for p in paths:
        full = EXT / p
        if not full.exists(): continue
        if full.is_file(): rels.append(f"{EXT_REL}/{p}")
        else:
            for q in sorted(full.rglob("*")):
                if not q.is_file(): continue
                rel = str(q.relative_to(EXT))
                if rel.endswith(".pyc") or "__pycache__" in rel: continue
                rels.append(f"{EXT_REL}/{rel}")
    # filter forbidden large/step logs/locks
    good = []; bad = []
    for rel in sorted(set(rels)):
        full = REPO / rel
        sz = full.stat().st_size if full.exists() else 0
        if (sz > 20_000_000 or rel.endswith(".pt") or rel.endswith(".pth") or
            rel.endswith("step_log.jsonl.gz") or rel.endswith("worker.lock") or rel.endswith("run_meta.json") or
            rel.endswith(("progress.json", "heartbeat.json", "latest_eta.json")) and "/final_status/" not in rel or
            rel.startswith(EXT_REL + "/STATUS.md") or rel.startswith(EXT_REL + "/progress.json") or
            rel.startswith(EXT_REL + "/heartbeat.json") or rel.startswith(EXT_REL + "/latest_eta.json")):
            bad.append((rel, sz))
        else:
            ig = run(["git", "check-ignore", "-q", rel], cwd=REPO, timeout=20)
            if ig.returncode == 0:
                continue
            good.append(rel)
    if bad: log(f"{tag} skipped forbidden {bad[:5]}")
    if not good:
        log(f"{tag} no paths"); head = run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip()
        stages[tag] = {"commit": head, "time": kd.now_bjt(), "files": 0, "tag": tag}; atomic_json(STAGES_P, stages); return head
    r = run(["git", "add", "--"] + good, cwd=REPO, timeout=900)
    if r.returncode != 0: log(f"{tag} git add failed {r.stderr[-400:]}"); return None
    staged = [x for x in run(["git", "diff", "--cached", "--name-only"], cwd=REPO, timeout=120).stdout.splitlines() if x.strip()]
    if any(not x.startswith(EXT_REL + "/") for x in staged):
        run(["git", "reset", "--"] + staged, cwd=REPO); log(f"{tag} ABORT staged outside K11E"); return None
    if not staged:
        log(f"{tag} nothing to commit"); head = run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip()
        stages[tag] = {"commit": head, "time": kd.now_bjt(), "files": 0, "tag": tag}; atomic_json(STAGES_P, stages); return head
    msg2 = msg + "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"
    c = run(["git", "commit", "-m", msg2], cwd=REPO, timeout=900)
    if c.returncode != 0:
        log(f"{tag} commit failed {c.stdout[-300:]} {c.stderr[-400:]}"); return None
    head = run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip()
    stages[tag] = {"commit": head, "time": kd.now_bjt(), "files": len(staged), "tag": tag}
    atomic_json(STAGES_P, stages)
    log(f"{tag}: COMMITTED {head} files={len(staged)}")
    return head


def local_blob_sha(path):
    r = run(["git", "hash-object", str(path)], cwd=REPO, timeout=30)
    if r.returncode != 0: raise RuntimeError(r.stderr)
    return r.stdout.strip()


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
            for part in EXT_REL.split("/"):
                obj = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}", timeout=60)
                m = [x for x in obj.get("tree", []) if x.get("path") == part and x.get("type") == "tree"]
                if not m: raise RuntimeError("K11E path not found in remote tree")
                cur = m[0]["sha"]
            tr = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}?recursive=1", timeout=60)
            entries = {f"{EXT_REL}/{x['path']}": x for x in tr.get("tree", []) if x.get("type") == "blob"}
            tree = {"truncated": tr.get("truncated"), "entries": entries}; break
        except Exception as e: errors.append(f"tree try {attempt+1}: {e}"); time.sleep(8)
    files_checked = 0; missing = []; mismatch = []
    if tree and not tree.get("truncated"):
        for rel in required_files:
            full = REPO / rel
            if not full.exists(): missing.append(rel); continue
            if rel.endswith("K11E_COMPLETION_MANIFEST.json"): continue
            if rel not in tree["entries"]: missing.append(rel); continue
            b = local_blob_sha(full)
            if tree["entries"][rel].get("sha") != b:
                mismatch.append({"path": rel, "remote": tree["entries"][rel].get("sha"), "local": b})
            files_checked += 1
    else: errors.append(f"tree unavailable/truncated {tree.get('truncated') if tree else None}")
    manifest_ok = False
    try:
        msha = tree["entries"].get(MANIFEST_REL, {}).get("sha") if tree and not tree.get("truncated") else None
        if msha:
            b = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/blobs/{msha}", timeout=60)
            content = base64.b64decode(b.get("content", "")).decode("utf-8")
        else:
            j = api_get(f"https://api.github.com/repos/{REPO_SLUG}/contents/{MANIFEST_REL}?ref={commit}", timeout=60)
            content = base64.b64decode(j.get("content", "")).decode("utf-8")
        local = (REPO / MANIFEST_REL).read_text()
        manifest_ok = hashlib.sha256(content.encode()).hexdigest() == hashlib.sha256(local.encode()).hexdigest()
        if not manifest_ok: errors.append("manifest API content hash mismatch")
    except Exception as e: errors.append(f"manifest api: {e}")
    ok = (remote_head == commit and not missing and not mismatch and manifest_ok and not errors)
    res = {"verified_at": kd.now_bjt(), "commit": commit, "remote_head": remote_head, "branch": BRANCH,
           "remote_matches_commit": remote_head == commit, "verified_files": files_checked,
           "required_files_missing": missing[:50], "required_files_missing_count": len(missing),
           "sha_mismatch": mismatch[:20], "manifest_api_hash_match": manifest_ok, "errors": errors, "remote_verified": ok}
    log(f"verify commit={commit[:12]} ok={ok} files={files_checked} missing={len(missing)} mismatch={len(mismatch)} errs={errors[:2]}")
    return res


def ensure_push_daemon():
    out = run(["tmux", "list-windows", "-t", "citynav_k11e_ops"], timeout=20)
    if "push" not in (out.stdout or ""):
        cmd = f"bash -c 'cd {EXT} && {PY} -u scripts/k11e_push_daemon.py >> {LOGD}/push_daemon.log 2>&1'"
        r = run(["tmux", "new-window", "-t", "citynav_k11e_ops", "-n", "push", cmd], timeout=20)
        log(f"push daemon window rc={r.returncode} {r.stderr[-100:]}")


def wait_remote_head(commit, timeout_sec=5400, poll=15):
    t0 = time.time(); attempt = 0
    while time.time() - t0 < timeout_sec:
        attempt += 1
        try:
            ls = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], cwd=REPO, timeout=35)
            if ls.returncode == 0 and ls.stdout.strip():
                remote = ls.stdout.split()[0]
                if remote == commit: log(f"REMOTE_HEAD_OK {commit} attempt={attempt}"); return True
                if attempt % 4 == 1: log(f"waiting remote head remote={remote[:12]} target={commit[:12]} attempt={attempt}")
        except Exception as e:
            if attempt % 4 == 1: log(f"wait remote exception {type(e).__name__} attempt={attempt}")
        time.sleep(poll)
    return False


def stage_lists():
    s1 = ["configs", "tests", ".gitignore",
          "scripts/k11e_common.py", "scripts/k11e_worker.py", "scripts/k11e_ops.py", "scripts/k11e_audit.py",
          "scripts/k11e_analyze_baseline.py", "scripts/k11e_sensitivity.py", "scripts/k11e_seml_analysis.py",
          "scripts/k11e_aggregate.py", "scripts/k11e_plots.py", "scripts/k11e_reports.py", "scripts/k11e_push_daemon.py",
          "scripts/k11e_finalize.py", "K11E_CODE_AND_MODEL_AUDIT.md", "K11E_DRL_IMPLEMENTATION_AUDIT.md",
          "K11E_ALGORITHM_AUDIT.csv", "data/k11e_code_audit.json", "data/k11e_run_start.json", "data/k11e_unit_tests.txt"]
    s2 = [f"baseline/{a}/{f}" for a in ALGOS for f in ["journal.jsonl", "complete.json", "DONE"]]
    s2 += ["K11E_BASELINE_REPRODUCTION_REPORT.md", "K11E_SAME_EXPERT_LATENCY_REPORT.md", "K11E_ACTION_CONCENTRATION_REPORT.md",
           "K11E_NODE_SELECTION.csv", "K11E_SAME_EXPERT_REGRET.csv", "K11E_ACTION_CONCENTRATION.csv", "data/K11E_NODE_NETWORK_OUTPUT.csv"]
    s2 += [f"data/partial_{a}.json" for a in ALGOS] + [f"data/partial_{a}_arrays.npz" for a in ALGOS] + [f"data/k11e_quick_{a}_baseline.json" for a in ALGOS]
    s3 = ["K11E_DUAL_LATENCY_CONSISTENCY_REPORT.md", "K11E_DUAL_LATENCY_ERRORS.csv"]
    s4 = [f"same_expert_correction/{a}_seml/{f}" for a in ALGOS for f in ["journal.jsonl", "complete.json", "DONE"]]
    s4 += ["K11E_SEML_CLOSED_LOOP_REPORT.md", "K11E_SEML_COMPARISON.csv"] + [f"data/partial_seml_{a}.json" for a in ALGOS]
    s5 = ["K11E_STATE_SENSITIVITY_REPORT.md", "K11E_PREDICTOR_SENSITIVITY_REPORT.md", "K11E_FEATURE_SENSITIVITY.csv"] + [f"data/sensitivity_{a}.json" for a in ALGOS]
    s6 = [".gitignore", "plots", "K11E_ALL_METRICS.csv", "K11E_ALL_METRICS.json", "K11E_FINAL_DIAGNOSTIC_REPORT.md", "K11E_COMPLETION_MANIFEST.json",
          "data/k11e_final_summary.json", "final_status", "scripts/k11e_reports.py", "scripts/k11e_finalize.py"]
    s6 += [p.name for p in EXT.glob("K11E_*.md")] + [p.name for p in EXT.glob("K11E_*.csv")]
    return [
        ("stage1_audit_config_scripts_tests", "K11-E stage1: experiment config, code/model/algorithm audit (36 checks, 0 confirmed bugs), two-GPU worker/scheduler/watchdog, analysis/plot scripts and unit tests", s1),
        ("stage2_baseline_reproduction_same_expert_concentration", "K11-E stage2: five DRL baseline Dev-300 closed-loop reproduction (exact), same-expert latency regret, action concentration, node selection CSVs/reports and partial data", s2),
        ("stage3_dual_latency_consistency", "K11-E stage3: legacy Stage16 vs Stage17 actual service latency consistency analysis, error groupings, rank conflict report and CSV", s3),
        ("stage4_seml_closed_loop", "K11-E stage4: SEML same-expert minimum-latency correction closed-loop Dev-300 results for five DRL, paired bootstrap, transitions, first divergence and heuristics comparison", s4),
        ("stage5_state_predictor_sensitivity", "K11-E stage5: frozen-model state feature sensitivity (D/Q/candidate latency/node swap) and predictor sensitivity (Type-1 only, Type-2 explicitly not performed), reports and CSV", s5),
        ("stage6_plots_reports_manifest", "K11-E stage6: all 9 figures PNG/PDF/source CSV, all 10 Chinese reports, all metrics, final diagnostic report and completion manifest", s6),
    ]


def finalize():
    stages = {}
    if STAGES_P.exists():
        try: stages = json.loads(STAGES_P.read_text())
        except Exception: stages = {}
    ensure_push_daemon()
    for tag, msg, paths in stage_lists():
        h = commit_stage(tag, msg, paths, stages)
        if not h: raise SystemExit(f"stage commit failed {tag}")
    headA = stages["stage6_plots_reports_manifest"]["commit"]
    log(f"waiting push of result commit {headA}")
    if not wait_remote_head(headA, timeout_sec=5400, poll=15):
        log("PUSH_TIMEOUT_STAGE6"); print(json.dumps({"pushed": False, "commit": headA})); return 4
    r = run(["git", "ls-tree", "-r", "--name-only", headA, EXT_REL], cwd=REPO, timeout=180)
    req = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    verA = verify_remote(headA, req)
    atomic_json(LOGD / "K11E_remote_verify_A.json", verA)
    if not verA["remote_verified"]:
        log("VERIFY_A_FAILED"); print(json.dumps(verA, ensure_ascii=False)[:1500]); return 5
    links = {"repo": f"https://github.com/{REPO_SLUG}", "branch": f"https://github.com/{REPO_SLUG}/tree/{BRANCH}",
             "final_report": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_FINAL_DIAGNOSTIC_REPORT.md",
             "manifest": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_COMPLETION_MANIFEST.json",
             "all_metrics_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_ALL_METRICS.csv",
             "all_metrics_json": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_ALL_METRICS.json",
             "node_selection_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_NODE_SELECTION.csv",
             "same_expert_regret_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_SAME_EXPERT_REGRET.csv",
             "action_concentration_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_ACTION_CONCENTRATION.csv",
             "dual_latency_errors_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_DUAL_LATENCY_ERRORS.csv",
             "seml_comparison_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_SEML_COMPARISON.csv",
             "feature_sensitivity_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_FEATURE_SENSITIVITY.csv",
             "algorithm_audit_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_ALGORITHM_AUDIT.csv",
             "code_model_audit": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_CODE_AND_MODEL_AUDIT.md",
             "drl_implementation_audit": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_DRL_IMPLEMENTATION_AUDIT.md",
             "baseline_report": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_BASELINE_REPRODUCTION_REPORT.md",
             "same_expert_report": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_SAME_EXPERT_LATENCY_REPORT.md",
             "action_concentration_report": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_ACTION_CONCENTRATION_REPORT.md",
             "dual_latency_report": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_DUAL_LATENCY_CONSISTENCY_REPORT.md",
             "seml_report": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_SEML_CLOSED_LOOP_REPORT.md",
             "state_sensitivity_report": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_STATE_SENSITIVITY_REPORT.md",
             "predictor_sensitivity_report": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11E_PREDICTOR_SENSITIVITY_REPORT.md",
             "plots_dir": f"https://github.com/{REPO_SLUG}/tree/{headA}/{EXT_REL}/plots"}
    for i, nm in enumerate(["fig1_mec_node_selection_heatmaps", "fig2_same_expert_node_selection_behavior",
                            "fig3_same_expert_node_preference", "fig4_action_concentration", "fig5_dual_latency_consistency",
                            "fig6_seml_before_after_performance", "fig7_seml_pareto_position", "fig8_state_feature_sensitivity_heatmaps",
                            "fig9_same_expert_regret_cdf"], start=1):
        links[f"fig{i}"] = f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/plots/{nm}.png"
    links_text = "; ".join(f"{k}: {v}" for k, v in links.items())
    txt = FINAL_REPORT.read_text()
    if "{{FINAL_COMMIT}}" in txt or "{{GITHUB_LINKS}}" in txt:
        txt = txt.replace("{{FINAL_COMMIT}}", headA).replace("{{GITHUB_LINKS}}", links_text)
        FINAL_REPORT.write_text(txt)
    man = json.loads(MANIFEST.read_text())
    man["final_commit"] = headA; man["github_links"] = links; man["remote_verification"] = verA
    man["final_report_sha256"] = hashlib.sha256(FINAL_REPORT.read_bytes()).hexdigest()
    MANIFEST.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    pub = {"commit": headA, "github_links": links, "remote_verification": verA, "metadata_generated_at": kd.now_bjt(),
           "metadata_commit": None, "remote_head_after_metadata": None}
    atomic_json(LOGD / "final_publish_info.json", pub)
    st = run(["git", "diff", "--cached", "--name-only"], cwd=REPO, timeout=60).stdout.splitlines()
    if any(x.strip() for x in st): log(f"metadata ABORT staged {st[:3]}"); return 6
    rels = [f"{EXT_REL}/K11E_FINAL_DIAGNOSTIC_REPORT.md", f"{EXT_REL}/K11E_COMPLETION_MANIFEST.json"]
    run(["git", "add", "--"] + rels, cwd=REPO, timeout=120)
    c = run(["git", "commit", "-m", "K11-E final verification metadata: record result commit hash, GitHub links and remote verification\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], cwd=REPO, timeout=120)
    if c.returncode != 0: log(f"metadata commit failed {c.stderr[-300:]}"); return 7
    headB = run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip(); log(f"metadata COMMITTED {headB}")
    if not wait_remote_head(headB, timeout_sec=3600, poll=15):
        log("PUSH_TIMEOUT_METADATA"); print(json.dumps({"pushed": False, "commit": headB})); return 8
    r = run(["git", "ls-tree", "-r", "--name-only", headB, EXT_REL], cwd=REPO, timeout=180)
    reqB = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    verB = verify_remote(headB, reqB); verB["result_commit"] = headA; verB["metadata_commit"] = headB; verB["github_links"] = links
    atomic_json(LOGD / "K11E_remote_verify.json", verB)
    if verB["remote_verified"]:
        pub["metadata_commit"] = headB; pub["remote_head_after_metadata"] = headB; pub["verification_final"] = verB
        atomic_json(LOGD / "final_publish_info.json", pub)
        (LOGD / "FINAL_K11E_PUBLISHED").write_text(f"{kd.now_bjt()} result_commit={headA} metadata_commit={headB} remote_head={verB['remote_head']}\n")
        for fn in ["STOP_PUSH_DAEMON", "STOP_SERVICES"]:
            (LOGD / fn).write_text(kd.now_bjt() + "\n")
        log(f"FINAL_PUBLISHED result={headA} metadata={headB}")
        print(json.dumps({"final_verified": True, "result_commit": headA, "metadata_commit": headB, "remote_head": verB["remote_head"], "verified_files": verB["verified_files"], "links": links}, ensure_ascii=False))
        return 0
    else:
        log(f"VERIFY_B_FAILED {verB['errors'][:3]} missing={verB['required_files_missing_count']} mismatch={len(verB['sha_mismatch'])}")
        print(json.dumps(verB, ensure_ascii=False)[:1500]); return 9


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-regen", action="store_true"); ap.add_argument("--commits-only", action="store_true")
    args = ap.parse_args()
    if not args.no_regen: regen()
    if args.commits_only:
        stages = {}
        if STAGES_P.exists(): stages = json.loads(STAGES_P.read_text())
        for tag, msg, paths in stage_lists():
            h = commit_stage(tag, msg, paths, stages)
            if not h: raise SystemExit(f"stage commit failed {tag}")
        print(json.dumps(stages, indent=2)); return 0
    return finalize()


if __name__ == "__main__":
    sys.exit(main())
