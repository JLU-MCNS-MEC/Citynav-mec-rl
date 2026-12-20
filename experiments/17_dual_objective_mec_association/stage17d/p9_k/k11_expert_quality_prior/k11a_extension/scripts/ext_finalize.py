#!/usr/bin/env python3
"""K11-A Extension finalizer: regenerate analysis/plots/reports, 7 staged commits,
push daemon collaboration, GitHub API subtree verification, metadata commit,
persistent verification and stop own K11-A Extension services only."""
from __future__ import annotations
import argparse, base64, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_common as ec

EXT = ec.EXT_ROOT; REPO = ec.REPO; LOGD = ec.SERVER_LOG_DIR
PY = "/home/zhangty/envs/citynav-mec/bin/python"
BRANCH = "exp/citynav-mec-fixed50m-topdown"
REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
EXT_REL = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension"
STAGES_P = LOGD / "ext_stages_done.json"
FINAL_REPORT = EXT / "K11A_EXTENSION_FINAL_REPORT.md"
MANIFEST_REL = f"{EXT_REL}/K11A_EXTENSION_COMPLETION_MANIFEST.json"


def now():
    return ec.now_bjt()


def log(msg):
    with open(LOGD / "finalize.log", "a") as f: f.write(f"{now()} {msg}\n")
    print(f"{now()} {msg}", flush=True)


def run(cmd, cwd=EXT, timeout=600):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)


def api_get(url, timeout=45):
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
               "ops.log", "recovery.log", "git_push_status.json", "last_report.json"]:
        src = LOGD / fn
        if src.exists(): shutil.copy2(src, dst / fn)
    reports = sorted((LOGD / "reports").glob("K11A_EXT_PROGRESS_REPORT_*.md"))
    if reports: shutil.copy2(reports[-1], dst / "K11A_EXT_LATEST_PROGRESS_REPORT.md")
    for fn in ["analysis.log", "plots.log", "finalize.log"]:
        src = LOGD / fn
        if src.exists(): shutil.copy2(src, dst / fn)


def regen():
    snapshot_status()
    for script in ["ext_collect_training.py", "ext_analysis.py", "ext_plots.py", "ext_reports.py"]:
        if script == "ext_collect_training.py":
            # do not re-gzip histories here (already collected once); just ensure manifest exists
            if not (EXT / "manifests" / "K11A_EXTENSION_TRAINING_ARTIFACT_MANIFEST.json").exists():
                r = run([PY, str(HERE / script)], timeout=900)
                log(f"{script} rc={r.returncode} err={r.stderr[-300:]}")
            continue
        r = run([PY, str(HERE / script)], timeout=1800)
        log(f"{script} rc={r.returncode} tail={(r.stdout or '')[-200:]} err={(r.stderr or '')[-300:]}")
        if r.returncode != 0: raise SystemExit(f"{script} failed rc={r.returncode}: {r.stderr[-1000:]}")
    for i in range(1, 9):
        pngs = list((EXT / "plots").glob(f"fig{i}_*.png")); pdfs = list((EXT / "plots").glob(f"fig{i}_*.pdf"))
        srcs = list((EXT / "plots/data").glob(f"fig{i}_source.csv"))
        if not pngs or not pdfs or not srcs: raise SystemExit(f"plots missing for fig{i}: {len(pngs)}/{len(pdfs)}/{len(srcs)}")


def commit_stage(tag, msg, paths, stages):
    if tag in stages:
        log(f"{tag} already committed {stages[tag].get('commit')}"); return stages[tag]["commit"]
    st = run(["git", "diff", "--cached", "--name-only"], cwd=REPO, timeout=60).stdout.splitlines()
    if any(x.strip() for x in st):
        log(f"{tag} ABORT pre-existing staged {st[:5]}"); return None
    rels = []
    for p in paths:
        full = EXT / p
        if full.exists():
            rels.append(f"{EXT_REL}/{p}")
    if not rels:
        log(f"{tag} no paths"); return None
    bad = []
    for rel in rels:
        fp = REPO / rel
        if fp.is_dir():
            for q in fp.rglob("*"):
                if q.is_file() and (q.stat().st_size > 20_000_000 or q.suffix in (".pt", ".pth")):
                    bad.append(str(q))
        elif fp.is_file() and fp.stat().st_size > 20_000_000:
            bad.append(rel)
    if bad:
        log(f"{tag} ABORT large {bad[:5]}"); return None
    r = run(["git", "add", "--"] + rels, cwd=REPO, timeout=900)
    if r.returncode != 0:
        log(f"{tag} git add failed {r.stderr[-400:]}"); return None
    staged = [x for x in run(["git", "diff", "--cached", "--name-only"], cwd=REPO, timeout=120).stdout.splitlines() if x.strip()]
    if any(not x.startswith(EXT_REL + "/") for x in staged):
        run(["git", "reset", "--"] + staged, cwd=REPO); log(f"{tag} ABORT staged outside extension"); return None
    if not staged:
        log(f"{tag} nothing to commit")
        head = run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip()
        stages[tag] = {"commit": head, "time": now(), "files": 0, "tag": tag}; atomic_json(STAGES_P, stages); return head
    msg2 = msg + "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"
    c = run(["git", "commit", "-m", msg2], cwd=REPO, timeout=900)
    if c.returncode != 0:
        log(f"{tag} commit failed {c.stdout[-300:]} {c.stderr[-400:]}"); return None
    head = run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip()
    stages[tag] = {"commit": head, "time": now(), "files": len(staged), "tag": tag}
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
            if ls.returncode == 0 and ls.stdout.strip():
                remote_head = ls.stdout.split()[0]; break
        except Exception as e:
            errors.append(f"ls-remote try {attempt}: {e}")
        time.sleep(8)
    if remote_head != commit: errors.append(f"remote_head {remote_head} != {commit}")
    tree = None
    for attempt in range(5):
        try:
            cur = commit; ok_path = True
            for part in EXT_REL.split("/"):
                obj = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}", timeout=60)
                m = [x for x in obj.get("tree", []) if x.get("path") == part and x.get("type") == "tree"]
                if not m: ok_path = False; break
                cur = m[0]["sha"]
            if not ok_path: raise RuntimeError("extension path not found in remote tree")
            tr = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}?recursive=1", timeout=60)
            entries = {f"{EXT_REL}/{x['path']}": x for x in tr.get("tree", []) if x.get("type") == "blob"}
            tree = {"truncated": tr.get("truncated"), "entries": entries}; break
        except Exception as e:
            errors.append(f"tree try {attempt+1}: {e}"); time.sleep(8)
    files_checked = 0; missing = []; mismatch = []
    if tree and not tree.get("truncated"):
        for rel in required_files:
            full = REPO / rel
            if not full.exists(): missing.append(rel); continue
            if rel not in tree["entries"]: missing.append(rel); continue
            b = local_blob_sha(full)
            if tree["entries"][rel].get("sha") != b:
                mismatch.append({"path": rel, "remote": tree["entries"][rel].get("sha"), "local": b})
            files_checked += 1
    else:
        errors.append(f"tree unavailable/truncated {tree.get('truncated') if tree else None}")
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
    except Exception as e:
        errors.append(f"manifest api: {e}")
    ok = (remote_head == commit and not missing and not mismatch and manifest_ok and not errors)
    res = {"verified_at": now(), "commit": commit, "remote_head": remote_head, "branch": BRANCH,
           "remote_matches_commit": remote_head == commit, "verified_files": files_checked,
           "required_files_missing": missing[:50], "required_files_missing_count": len(missing),
           "sha_mismatch": mismatch[:20], "manifest_api_hash_match": manifest_ok, "errors": errors,
           "remote_verified": ok}
    log(f"verify commit={commit[:12]} ok={ok} files={files_checked} missing={len(missing)} mismatch={len(mismatch)} errs={errors[:2]}")
    return res


def ensure_push_daemon():
    out = run(["tmux", "list-windows", "-t", "citynav_k11a_ext_ops"], timeout=20)
    if "push" not in (out.stdout or ""):
        cmd = f"bash -c 'cd {EXT} && {PY} -u scripts/ext_push_daemon.py >> {LOGD}/push_daemon.log 2>&1'"
        run(["tmux", "new-window", "-t", "citynav_k11a_ext_ops", "-n", "push", cmd], timeout=20)


def wait_remote_head(commit, timeout_sec=3600, poll=15):
    t0 = time.time(); attempt = 0
    while time.time() - t0 < timeout_sec:
        attempt += 1
        try:
            ls = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], cwd=REPO, timeout=35)
            if ls.returncode == 0 and ls.stdout.strip():
                remote = ls.stdout.split()[0]
                if remote == commit:
                    log(f"REMOTE_HEAD_OK {commit} attempt={attempt}"); return True
                if attempt % 4 == 1: log(f"waiting remote head remote={remote[:12]} target={commit[:12]} attempt={attempt}")
        except Exception as e:
            if attempt % 4 == 1: log(f"wait remote exception {type(e).__name__} attempt={attempt}")
        time.sleep(poll)
    return False


def stage_lists():
    s1 = ["configs", "scripts/ext_common.py", "scripts/ext_metrics.py", "scripts/ext_train.py", "scripts/ext_eval_worker.py",
          "scripts/ext_ops.py", "scripts/ext_select.py", "scripts/ext_audit_pretrain.py", "scripts/ext_collect_training.py",
          "scripts/ext_push_daemon.py", "scripts/ext_finalize.py", "scripts/run_ext_worker.sh", "tests",
          "K11A_EXTENSION_PRETRAIN_AUDIT.md", "RAGA_IMPLEMENTATION_AUDIT.md",
          "data/k11a_ext_pretrain_audit.json", "data/raga_unit_tests_result.json", "data/raga_pytest.txt",
          "data/ext_run_start.json", ".gitignore"]
    s2 = ["raga", "RAGA_DEV300_VAL_SEEN_REPORT.md", "data/k11a_raga_counterfactual_analysis.json"]
    s3 = ["sac/training", "td3/training", "manifests", "data/k11a_extension_training_artifact_manifest.json",
          "data/k11a_training_stats.json", "data/k11a_training_stats.csv", "data/k11a_training_m100_curves.csv",
          "K11A_SAC_TRAINING_REPORT.md", "K11A_TD3_TRAINING_REPORT.md"]
    s4 = ["dev300", "data/selection_sac.json", "data/selection_td3.json", "data/k11a_c1_selection_summary.json",
          "K11A_C1_CHECKPOINT_SELECTION.csv", "K11A_FIVE_DRL_C1_SELECTION.md"]
    s5 = ["val_seen", "K11A_FIVE_DRL_VAL_SEEN_REPORT.md"]
    s6 = ["K10A_VS_K11A_FIVE_DRL_COMPARISON.md", "K11A_DRL_VS_GREEDY_ANALYSIS.md", "K11A_PARETO_AND_LCSR_ANALYSIS.md",
          "K11A_EXPERT_SELECTION_ANALYSIS.md", "K11A_EXTENSION_ALL_METRICS.csv", "K11A_EXTENSION_ALL_METRICS.json",
          "K11A_EXTENSION_LCSR_CURVES.csv", "K11A_PAIRED_SUCCESS_ANALYSIS.csv", "K11A_EXPERT_SELECTION_RATIOS.csv",
          "plots", "data/k11a_final_summary.json", "data/k10a_vs_k11a_five_drl_comparison.json",
          "data/k11a_pareto.json", "data/k11a_pareto_points.csv", "data/k11a_ext_paired_success_analysis.json",
          "data/k11a_ext_val_seen_lcsr_curves.csv", "data/k11a_ext_all_lcsr_curves.csv",
          "data/k11a_ext_weight_sensitivity.csv", "scripts/ext_analysis.py", "scripts/ext_plots.py", "scripts/ext_reports.py"]
    s7 = ["K11A_EXTENSION_FINAL_REPORT.md", "K11A_EXTENSION_COMPLETION_MANIFEST.json", "final_status",
          "scripts/ext_finalize.py", "scripts/ext_push_daemon.py", "configs/ext_config.json", ".gitignore"]
    return [("stage1_audit_config_raga_tests_services", "K11-A Extension stage1: configs, K11-A state/reward audit, RAGA implementation/unit tests, autonomous scheduler/watchdog scripts", s1),
            ("stage2_raga_results", "K11-A Extension stage2: RAGA Dev-300 and Val-Seen complete closed-loop results, counterfactual same-state Weighted01 analysis and report", s2),
            ("stage3_training_complete", "K11-A Extension stage3: K11-A SAC and TD3 training completed 5000 episodes; configs, logs, stats, checkpoint SHA manifests and training reports", s3),
            ("stage4_dev300_c1_selection", "K11-A Extension stage4: SAC/TD3 Dev-300 18 candidate checkpoints evaluated, five-DRL C1 selection table and report", s4),
            ("stage5_val_seen_complete", "K11-A Extension stage5: SAC/TD3 selected-checkpoint Val-Seen 2498 closed-loop results and report", s5),
            ("stage6_comparison_plots", "K11-A Extension stage6: five-DRL comparison, K10-A vs K11-A paired analysis, RAGA/heuristics, expert selection, Pareto/LCSR, 8 figures and data", s6),
            ("stage7_final_report_manifest", "K11-A Extension stage7: final Chinese report, completion manifest, final status snapshot", s7)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--commits-only", action="store_true"); ap.add_argument("--no-regen", action="store_true")
    args = ap.parse_args()
    if not args.no_regen: regen()
    snapshot_status()
    stages = {}
    if STAGES_P.exists():
        try: stages = json.loads(STAGES_P.read_text())
        except Exception: stages = {}
    ensure_push_daemon()
    for tag, msg, paths in stage_lists():
        h = commit_stage(tag, msg, paths, stages)
        if not h: raise SystemExit(f"stage commit failed {tag}")
    if args.commits_only:
        print(json.dumps(stages, indent=2)); return 0
    headA = stages["stage7_final_report_manifest"]["commit"]
    log(f"waiting push of result commit {headA}")
    if not wait_remote_head(headA, timeout_sec=5400, poll=15):
        log("PUSH_TIMEOUT_STAGE7"); print(json.dumps({"pushed": False, "commit": headA})); return 4
    r = run(["git", "ls-tree", "-r", "--name-only", headA, EXT_REL], cwd=REPO, timeout=180)
    req = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    verA = verify_remote(headA, req)
    atomic_json(LOGD / "K11A_ext_remote_verify_A.json", verA)
    if not verA["remote_verified"]:
        log("VERIFY_A_FAILED"); print(json.dumps(verA, ensure_ascii=False)[:1000]); return 5
    links = {"repo": f"https://github.com/{REPO_SLUG}", "branch": f"https://github.com/{REPO_SLUG}/tree/{BRANCH}",
             "final_report": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11A_EXTENSION_FINAL_REPORT.md",
             "manifest": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11A_EXTENSION_COMPLETION_MANIFEST.json",
             "all_metrics_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11A_EXTENSION_ALL_METRICS.csv",
             "all_metrics_json": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11A_EXTENSION_ALL_METRICS.json",
             "c1_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11A_C1_CHECKPOINT_SELECTION.csv",
             "paired_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11A_PAIRED_SUCCESS_ANALYSIS.csv",
             "expert_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11A_EXPERT_SELECTION_RATIOS.csv",
             "lcsr_csv": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11A_EXTENSION_LCSR_CURVES.csv",
             "plots_dir": f"https://github.com/{REPO_SLUG}/tree/{headA}/{EXT_REL}/plots",
             "raga_audit": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/RAGA_IMPLEMENTATION_AUDIT.md",
             "pretrain_audit": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/K11A_EXTENSION_PRETRAIN_AUDIT.md",
             "raga_report": f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/RAGA_DEV300_VAL_SEEN_REPORT.md"}
    for i, nm in enumerate(["fig1_k10a_k11a_five_drl_training_curves_2x3", "fig2_k11a_five_algorithm_training_curves_1x3",
                            "fig3_per_algorithm_k10a_vs_k11a_5x3", "fig4_k11a_five_drl_vs_heuristics_val_seen",
                            "fig5_k10a_vs_k11a_same_algorithm_2x2", "fig6_sr_latency_pareto_front",
                            "fig7_lcsr_curves", "fig8_expert_selection_ratios"], start=1):
        links[f"fig{i}"] = f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/plots/{nm}.png"
    links["fig2b"] = f"https://github.com/{REPO_SLUG}/blob/{headA}/{EXT_REL}/plots/fig2b_k11a_five_algorithm_reward_zoom.png"
    links_text = "; ".join(f"{k}: {v}" for k, v in links.items())
    txt = FINAL_REPORT.read_text().replace("{{FINAL_COMMIT}}", headA).replace("{{GITHUB_LINKS}}", links_text)
    FINAL_REPORT.write_text(txt)
    man = json.loads((EXT / "K11A_EXTENSION_COMPLETION_MANIFEST.json").read_text())
    man["final_commit"] = headA; man["github_links"] = links; man["remote_verification"] = verA
    man["final_report_sha256"] = hashlib.sha256(FINAL_REPORT.read_bytes()).hexdigest()
    (EXT / "K11A_EXTENSION_COMPLETION_MANIFEST.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    pub = {"commit": headA, "github_links": links, "remote_verification": verA, "metadata_generated_at": now(),
           "metadata_commit": None, "remote_head_after_metadata": None}
    atomic_json(LOGD / "final_publish_info.json", pub)
    # metadata commit B
    st = run(["git", "diff", "--cached", "--name-only"], cwd=REPO, timeout=60).stdout.splitlines()
    if any(x.strip() for x in st): log(f"metadata ABORT staged {st[:3]}"); return 6
    rels = [f"{EXT_REL}/K11A_EXTENSION_FINAL_REPORT.md", f"{EXT_REL}/K11A_EXTENSION_COMPLETION_MANIFEST.json"]
    run(["git", "add", "--"] + rels, cwd=REPO, timeout=120)
    c = run(["git", "commit", "-m", "K11-A Extension final verification metadata: record result commit hash, GitHub links and remote verification\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], cwd=REPO, timeout=120)
    if c.returncode != 0: log(f"metadata commit failed {c.stderr[-300:]}"); return 7
    headB = run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip()
    log(f"metadata COMMITTED {headB}")
    if not wait_remote_head(headB, timeout_sec=3600, poll=15):
        log("PUSH_TIMEOUT_METADATA"); print(json.dumps({"pushed": False, "commit": headB})); return 8
    r = run(["git", "ls-tree", "-r", "--name-only", headB, EXT_REL], cwd=REPO, timeout=180)
    reqB = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    verB = verify_remote(headB, reqB); verB["result_commit"] = headA; verB["metadata_commit"] = headB; verB["github_links"] = links
    atomic_json(LOGD / "K11A_ext_remote_verify.json", verB)
    if verB["remote_verified"]:
        pub["metadata_commit"] = headB; pub["remote_head_after_metadata"] = headB; pub["verification_final"] = verB
        atomic_json(LOGD / "final_publish_info.json", pub)
        (LOGD / "FINAL_K11A_EXT_PUBLISHED").write_text(f"{now()} result_commit={headA} metadata_commit={headB} remote_head={verB['remote_head']}\n")
        for fn in ["STOP_PUSH_DAEMON", "STOP_SERVICES"]:
            (LOGD / fn).write_text(now() + "\n")
        for sess in ["citynav_k11a_ext_ops", "citynav_k11a_ext"]:
            try: run(["tmux", "kill-session", "-t", sess], cwd=REPO, timeout=20); log(f"killed own tmux {sess}")
            except Exception as e: log(f"tmux kill {sess}: {e}")
        log(f"FINAL_PUBLISHED result={headA} metadata={headB}")
        print(json.dumps({"final_verified": True, "result_commit": headA, "metadata_commit": headB, "remote_head": verB["remote_head"], "verified_files": verB["verified_files"], "links": links}, ensure_ascii=False))
        return 0
    else:
        log(f"VERIFY_B_FAILED {verB['errors'][:3]} missing={verB['required_files_missing_count']} mismatch={len(verB['sha_mismatch'])}")
        print(json.dumps(verB, ensure_ascii=False)[:1500]); return 9


if __name__ == "__main__":
    sys.exit(main())
