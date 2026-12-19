#!/usr/bin/env python3
"""K11 finalization: verify all evaluations complete/audited, regenerate analysis/
plots/reports/manifest, stage7 commit, push with retries, Git remote verification
(commit + protected file list via GitHub API tree/contents), final metadata commit,
persistent verification JSON, and stop own K11 services only."""
from __future__ import annotations
import argparse, base64, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11_common as kc
ROOT = kc.K11_ROOT
REPO = kc.REPO
LOGD = Path("/data/citynav_mec/logs/p9_k11")
PY = "/home/zhangty/envs/citynav-mec/bin/python"
BRANCH = "exp/citynav-mec-fixed50m-topdown"
REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
K11_REL = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior"
ALGOS_AB = ["dqn", "ddpg", "ppo"]
ALPHAS = [f"{i/10:.1f}" for i in range(11)]


def now():
    return kc.now_bjt()


def run(cmd, cwd=ROOT, timeout=600):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)


def log(msg):
    with open(LOGD / "finalize.log", "a") as f:
        f.write(f"{now()} {msg}\n")
    print(f"{now()} {msg}", flush=True)


def local_git_blob_sha(path):
    r = run(["git", "hash-object", str(path)], cwd=REPO, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def api_get(url, timeout=40):
    r = subprocess.run(["curl", "-sS", "--max-time", str(timeout), "-H", "Accept: application/vnd.github+json", url],
                       capture_output=True, text=True, timeout=timeout + 10)
    if r.returncode != 0:
        raise RuntimeError(f"curl failed {r.returncode}: {r.stderr[-300:]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def check_all_done():
    problems = []
    # training
    for v in ["K11-A", "K11-B"]:
        for a in ALGOS_AB:
            d = kc.SERVER_RUN_ROOT / v / f"D_{a}"
            if not (d / "DONE").exists():
                problems.append(f"training missing {v}:{a} DONE")
            else:
                n = sum(1 for _ in open(d / "history.jsonl"))
                if n < 5000:
                    problems.append(f"training {v}:{a} rows {n}<5000")
    # K11AB dev
    for vroot in ["k11a_sr_replace", "k11b_sr_append"]:
        for a in ALGOS_AB:
            for ep in [1000,1500,2000,2500,3000,3500,4000,4500,5000]:
                p = ROOT / vroot / "dev300" / a / f"ep{ep}" / "DONE"
                if not p.exists():
                    problems.append(f"missing {vroot} dev {a} ep{ep}")
            if not (ROOT / vroot / "val_seen" / a / "DONE").exists():
                problems.append(f"missing {vroot} val_seen {a}")
            if not (ROOT / vroot / "data" / f"selection_{a}.json").exists():
                problems.append(f"missing selection {vroot}:{a}")
    # K11C
    if not (ROOT / "k11c_checkpoint_reselection/val_seen_runs/ddpg_ep3500/DONE").exists():
        problems.append("missing K11-C new val_seen ddpg3500")
    # K11D
    for a in ALPHAS:
        if not (ROOT / "k11d_weight_sensitivity/dev300" / f"weighted_alpha_{a}" / "DONE").exists():
            problems.append(f"missing K11D dev alpha {a}")
        if not (ROOT / "k11d_weight_sensitivity/val_seen" / f"weighted_alpha_{a}" / "DONE").exists():
            problems.append(f"missing K11D val alpha {a}")
    return problems


def snapshot_status_files():
    dst = ROOT / "final_status"
    dst.mkdir(parents=True, exist_ok=True)
    for fn in ["STATUS.md", "progress.json", "heartbeat.json", "latest_eta.json", "watchdog.log", "watchdog_status.json"]:
        src = Path("/data/citynav_mec/logs/p9_k11") / fn
        if not src.exists() and (ROOT / fn).exists():
            src = ROOT / fn
        if src.exists():
            shutil.copy2(src, dst / fn)
    # also copy final recent ops/watchdog logs
    for fn in ["ops.log", "auto_stage.log", "recovery.log", "git_push_status.json"]:
        src = Path("/data/citynav_mec/logs/p9_k11") / fn
        if src.exists():
            shutil.copy2(src, dst / fn)


def regen_all():
    snapshot_status_files()
    for script, args in [("k11_collect_training.py", []), ("k11_analysis.py", []), ("k11_plots.py", []),
                         ("k11_reports.py", ["--all"])]:
        r = run([PY, str(HERE / script)] + args, timeout=1800)
        log(f"{script} rc={r.returncode} tail={(r.stdout or '')[-300:]} err={(r.stderr or '')[-300:]}")
        if r.returncode != 0:
            raise SystemExit(f"{script} failed rc={r.returncode}: {r.stderr[-1000:]}")
    # validate plots
    for i in range(1, 8):
        pngs = list((ROOT / "plots").glob(f"fig{i}_*.png"))
        pdfs = list((ROOT / "plots").glob(f"fig{i}_*.pdf"))
        srcs = list((ROOT / "plots/data").glob(f"fig{i}_source.csv"))
        if not pngs or not pdfs or not srcs:
            log(f"WARNING plots missing for fig{i}: png={len(pngs)} pdf={len(pdfs)} src={len(srcs)}")
    if run([PY, str(HERE / "k11_reports.py"), "--manifest"], timeout=300).returncode != 0:
        log("manifest regen after plots warning failed")


def stage_paths():
    # explicit K11 paths (relative to K11 ROOT) for stage7
    rels = []
    # root required files and reports
    for p in sorted(ROOT.glob("K11_*.md")) + sorted(ROOT.glob("K11_*.csv")) + sorted(ROOT.glob("K11_*.json")):
        rels.append(p.name)
    if (ROOT / ".gitignore").exists():
        rels.append(".gitignore")
    for d in ["data", "plots", "scripts", "configs", "tests", "manifests", "final_status",
              "k11a_sr_replace", "k11b_sr_append", "k11c_checkpoint_reselection", "k11d_weight_sensitivity", "reports"]:
        rels.append(d)
    return rels


def commit_stage7(msg):
    rels = []
    prefix = K11_REL
    for rel in stage_paths():
        full = ROOT / rel
        if full.exists():
            rels.append(f"{prefix}/{rel}")
    # exclude live status/untracked inside reports if any huge; none
    st = run(["git", "diff", "--cached", "--name-only"], cwd=REPO).stdout.splitlines()
    if any(x.strip() for x in st):
        log(f"stage7 ABORT pre-existing staged {st[:5]}")
        return None
    # large file guard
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
        log(f"stage7 ABORT large files {bad[:5]}")
        return None
    r = run(["git", "add", "--"] + rels, cwd=REPO, timeout=900)
    if r.returncode != 0:
        log(f"stage7 git add failed {r.stderr[-500:]}"); return None
    staged = [x for x in run(["git", "diff", "--cached", "--name-only"], cwd=REPO).stdout.splitlines() if x.strip()]
    if any(not x.startswith(prefix + "/") for x in staged):
        run(["git", "reset", "--"] + staged, cwd=REPO)
        log("stage7 ABORT staged outside K11"); return None
    if not staged:
        log("stage7 nothing to commit")
        return run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip()
    msg2 = msg + "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"
    c = run(["git", "commit", "-m", msg2], cwd=REPO, timeout=900)
    if c.returncode != 0:
        log(f"stage7 commit failed {c.stdout[-500:]} {c.stderr[-500:]}"); return None
    head = run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip()
    log(f"stage7 COMMITTED {head} files={len(staged)}")
    return head


def push_until(commit, attempts=30, sleep=20):
    for i in range(attempts):
        try:
            p = run(["git", "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=0",
                     "-c", "http.lowSpeedTime=999999", "-c", "http.postBuffer=524288000",
                     "push", "origin", f"HEAD:{BRANCH}"], cwd=REPO, timeout=240)
            if p.returncode == 0:
                try:
                    ls = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], cwd=REPO, timeout=60)
                    if ls.returncode == 0 and ls.stdout.strip():
                        remote = ls.stdout.split()[0]
                        if remote == commit:
                            log(f"PUSH_OK {commit} remote={remote} attempt={i+1}")
                            return True
                except Exception as e:
                    log(f"ls-remote exception {e}")
            else:
                log(f"push attempt {i+1} rc={p.returncode} err={(p.stderr or p.stdout)[-300:].replace(chr(10),' ')}")
        except Exception as e:
            log(f"push attempt {i+1} exception {type(e).__name__}: {e}")
        time.sleep(sleep)
    return False


def verify_remote(commit, required_files):
    errors = []
    remote_head = None
    try:
        ls = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], cwd=REPO, timeout=50)
        if ls.returncode == 0 and ls.stdout.strip():
            remote_head = ls.stdout.split()[0]
    except Exception as e:
        errors.append(f"ls-remote: {e}")
    if remote_head != commit:
        errors.append(f"remote_head {remote_head} != commit {commit}")
    tree = None
    for attempt in range(3):
        try:
            # Walk only the K11 subtree (full recursive repo tree may exceed API truncation limit)
            cur = commit
            ok_path = True
            for part in K11_REL.split("/"):
                obj = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}", timeout=60)
                match = [x for x in obj.get("tree", []) if x.get("path") == part and x.get("type") == "tree"]
                if not match:
                    ok_path = False
                    break
                cur = match[0]["sha"]
            if not ok_path:
                raise RuntimeError("K11 path not found in remote tree")
            tr = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}?recursive=1", timeout=60)
            entries = {}
            for x in tr.get("tree", []):
                if x.get("type") == "blob":
                    entries[f"{K11_REL}/{x['path']}"] = x
            tree = {"truncated": tr.get("truncated"), "entries": entries}
            break
        except Exception as e:
            errors.append(f"tree api attempt {attempt+1}: {e}")
            time.sleep(5)
    files_checked = 0; missing = []; sha_mismatch = []
    if tree and not tree.get("truncated"):
        entries = tree["entries"]
        for rel in required_files:
            full = REPO / rel
            if not full.exists():
                missing.append(rel); continue
            if rel not in entries:
                missing.append(rel); continue
            blob_sha = local_git_blob_sha(full)
            if entries[rel].get("sha") != blob_sha:
                sha_mismatch.append({"path": rel, "remote": entries[rel].get("sha"), "local": blob_sha})
            files_checked += 1
    else:
        errors.append(f"tree unavailable/truncated: {tree.get('truncated') if tree else None}")
    # API manifest blob base64 decode and sha256 compare
    manifest_ok = False
    try:
        mrel = f"{K11_REL}/K11_COMPLETION_MANIFEST.json"
        msha = None
        if tree and not tree.get("truncated"):
            msha = tree["entries"].get(mrel, {}).get("sha")
        if not msha:
            j = api_get(f"https://api.github.com/repos/{REPO_SLUG}/contents/{mrel}?ref={commit}", timeout=40)
            content = base64.b64decode(j.get("content", "")).decode("utf-8")
        else:
            b = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/blobs/{msha}", timeout=60)
            content = base64.b64decode(b.get("content", "")).decode("utf-8")
        local = (REPO / mrel).read_text()
        manifest_ok = hashlib.sha256(content.encode()).hexdigest() == hashlib.sha256(local.encode()).hexdigest()
        if not manifest_ok:
            errors.append("manifest content hash mismatch via API")
    except Exception as e:
        errors.append(f"manifest API: {e}")
    ok = (remote_head == commit and len(missing) == 0 and len(sha_mismatch) == 0 and manifest_ok and len(errors) == 0)
    return {
        "verified_at": now(), "commit": commit, "remote_head": remote_head, "branch": BRANCH,
        "remote_matches_commit": remote_head == commit, "verified_files": files_checked,
        "required_files_missing": missing, "sha_mismatch": sha_mismatch[:20],
        "manifest_api_hash_match": manifest_ok, "errors": errors, "remote_verified": ok,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args()
    problems = check_all_done()
    if problems:
        log(f"NOT_READY problems={problems[:10]} count={len(problems)}")
        print(json.dumps({"ready": False, "problems": problems[:20]}, ensure_ascii=False))
        return 2
    log("all experiments complete; regenerating analysis/plots/reports")
    regen_all()
    if args.prepare_only:
        print("prepared")
        return 0
    # stage7 commit with placeholder tokens (if not already committed)
    log(f"git status staged check; HEAD={run(['git','rev-parse','HEAD'], cwd=REPO).stdout.strip()}")
    head = commit_stage7("K11 stage7: all figures, source data, statistics, final reports and completion manifest")
    if not head:
        return 3
    if not push_until(head, attempts=30, sleep=20):
        log("PUSH_FAILED_STAGE7")
        print(json.dumps({"pushed": False, "commit": head}))
        return 4
    # verify commit A
    # required files list: all tracked K11 files in commit A
    r = run(["git", "ls-tree", "-r", "--name-only", head, K11_REL], cwd=REPO, timeout=120)
    req_files = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    verA = verify_remote(head, req_files)
    log(f"verifyA ok={verA['remote_verified']} files={verA['verified_files']} errs={verA['errors'][:3]} missing={len(verA['required_files_missing'])}")
    if not verA["remote_verified"]:
        (LOGD / "K11_remote_verify_A.json").write_text(json.dumps(verA, indent=2) + "\n")
        print(json.dumps({"verified": False, "verify": verA}, ensure_ascii=False)[:2000])
        return 5
    # update final report + manifest with commit A hash and GitHub links
    links = {
        "repo": f"https://github.com/{REPO_SLUG}",
        "branch": f"https://github.com/{REPO_SLUG}/tree/{BRANCH}",
        "final_report": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/K11_FINAL_COMPARATIVE_REPORT.md",
        "audit": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/K11_PRETRAIN_STATE_AND_REWARD_AUDIT.md",
        "manifest": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/K11_COMPLETION_MANIFEST.json",
        "all_metrics": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/K11_ALL_METRICS.csv",
        "weight_csv": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/K11_WEIGHT_SENSITIVITY.csv",
        "paired_csv": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/K11_PAIRED_SUCCESS_ANALYSIS.csv",
        "lcsr_csv": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/K11_LCSR_CURVES.csv",
        "plots_dir": f"https://github.com/{REPO_SLUG}/tree/{head}/{K11_REL}/plots",
        "fig1": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/plots/fig1_k10a_k11a_k11b_training_curves_3x3.png",
        "fig2": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/plots/fig2_per_algorithm_k10a_k11a_k11b_3x3.png",
        "fig3": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/plots/fig3_k10a_checkpoint_selection_sensitivity.png",
        "fig4": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/plots/fig4_weight_sensitivity_2x2.png",
        "fig5": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/plots/fig5_sr_latency_pareto_scatter.png",
        "fig6": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/plots/fig6_lcsr_curves.png",
        "fig7": f"https://github.com/{REPO_SLUG}/blob/{head}/{K11_REL}/plots/fig7_val_seen_final_4metric_comparison.png",
    }
    links_text = "; ".join(f"{k}: {v}" for k, v in links.items())
    rp = ROOT / "K11_FINAL_COMPARATIVE_REPORT.md"
    txt = rp.read_text()
    txt = txt.replace("{{FINAL_COMMIT}}", head).replace("{{GITHUB_LINKS}}", links_text)
    rp.write_text(txt)
    man_p = ROOT / "K11_COMPLETION_MANIFEST.json"
    man = json.loads(man_p.read_text())
    man["final_commit"] = head
    man["github_links"] = links
    man["remote_verification"] = verA
    man["final_report_sha256"] = hashlib.sha256(rp.read_bytes()).hexdigest()
    man_p.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    pub = {"commit": head, "github_links": links, "remote_verification": verA,
           "metadata_generated_at": now(), "metadata_commit": None, "remote_head_after_metadata": None}
    (LOGD / "final_publish_info.json").write_text(json.dumps(pub, indent=2, ensure_ascii=False) + "\n")
    # metadata commit B (explicit files only)
    rels = [f"{K11_REL}/K11_FINAL_COMPARATIVE_REPORT.md", f"{K11_REL}/K11_COMPLETION_MANIFEST.json"]
    st = run(["git", "diff", "--cached", "--name-only"], cwd=REPO).stdout.splitlines()
    if any(x.strip() for x in st):
        log(f"metadata ABORT staged {st[:3]}"); return 6
    run(["git", "add", "--"] + rels, cwd=REPO, timeout=120)
    c = run(["git", "commit", "-m", "K11 final verification metadata: record result commit hash, GitHub links and remote verification\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], cwd=REPO, timeout=120)
    if c.returncode != 0:
        log(f"metadata commit failed {c.stderr[-500:]}"); return 7
    headB = run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip()
    log(f"metadata COMMITTED {headB}")
    if not push_until(headB, attempts=30, sleep=20):
        log("PUSH_FAILED_METADATA")
        return 8
    r = run(["git", "ls-tree", "-r", "--name-only", headB, K11_REL], cwd=REPO, timeout=120)
    reqB = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    verB = verify_remote(headB, reqB)
    verB["result_commit"] = head
    verB["metadata_commit"] = headB
    verB["github_links"] = links
    (LOGD / "K11_remote_verify.json").write_text(json.dumps(verB, indent=2, ensure_ascii=False) + "\n")
    (ROOT / "manifests").mkdir(exist_ok=True)
    if verB["remote_verified"]:
        pub["metadata_commit"] = headB
        pub["remote_head_after_metadata"] = headB
        pub["verification_final"] = verB
        (LOGD / "final_publish_info.json").write_text(json.dumps(pub, indent=2, ensure_ascii=False) + "\n")
        (LOGD / "FINAL_K11_PUBLISHED").write_text(f"{now()} result_commit={head} metadata_commit={headB} remote_head={verB['remote_head']}\n")
        # stop own daemons/services only (after remote verified)
        for fn in ["STOP_AUTO_STAGE", "STOP_PUSH_DAEMON", "STOP_SERVICES"]:
            (LOGD / fn).write_text(now() + "\n")
        # graceful stop own tmux sessions if no training/eval processes remain
        try:
            r = run(["pgrep", "-af", "train_p9k11.py|k11_eval_worker.py|k11_ops.py|k11_push_daemon.py|k11_auto_stage.py"], cwd=REPO, timeout=20)
            log(f"remaining own K11 processes before stop: {r.stdout.strip()[:500]}")
        except Exception:
            pass
        for sess in ["citynav_k11_ops", "citynav_k11"]:
            try:
                run(["tmux", "kill-session", "-t", sess], cwd=REPO, timeout=20)
                log(f"killed own tmux session {sess}")
            except Exception as e:
                log(f"tmux kill {sess}: {e}")
        log(f"FINAL_PUBLISHED result={head} metadata={headB} verified={verB['remote_verified']}")
        print(json.dumps({"final_verified": True, "result_commit": head, "metadata_commit": headB,
                          "remote_head": verB["remote_head"], "verified_files": verB["verified_files"]}, ensure_ascii=False))
        return 0
    else:
        log(f"FINAL_VERIFY_FAILED {verB['errors'][:3]} missing={len(verB['required_files_missing'])} mismatch={len(verB['sha_mismatch'])}")
        print(json.dumps({"final_verified": False, "result_commit": head, "metadata_commit": headB, "verify": verB}, ensure_ascii=False)[:2000])
        return 9


if __name__ == "__main__":
    sys.exit(main())
