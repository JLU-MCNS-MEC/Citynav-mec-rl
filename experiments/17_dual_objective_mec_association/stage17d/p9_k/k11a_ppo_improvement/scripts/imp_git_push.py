#!/usr/bin/env python3
"""Selective staged GitHub commit/push helper for K11-A PPO improvement.

Only commits files inside this new experiment directory; never force-pushes;
verifies remote commit and key file SHA via GitHub API (raw.githubusercontent
is unreachable on this host).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imp_common as ic

REPO = ic.REPO
REL = str(ic.ROOT.relative_to(REPO))
SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
BRANCH = ic.CONFIG["branch"]
OPS = ic.SERVER_ROOT / "ops"


def git(args, timeout=300):
    r = subprocess.run(["git"] + args, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def current_head():
    rc, out, _ = git(["rev-parse", "HEAD"], 30)
    return out.strip() if rc == 0 else None


def remote_sha():
    rc, out, err = git(["ls-remote", "origin", f"refs/heads/{BRANCH}"], 90)
    return (out.split()[0] if rc == 0 and out.strip() else None), err


def api_json(url):
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "citynav-k11a-improve-verify",
                                                       "Accept": "application/vnd.github+json"})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last = e; time.sleep(3 + attempt * 3)
    raise last


def verify_remote_files(commit, key_files):
    rsha, err = remote_sha()
    errs = []
    if rsha != commit:
        errs.append(f"remote sha {rsha} != {commit}")
    checked = []
    for rel in key_files:
        p = REPO / rel
        if not p.exists():
            errs.append(f"local missing {rel}"); continue
        local_sha = ic.sha256_file(p)
        try:
            url = f"https://api.github.com/repos/{SLUG}/contents/{urllib.parse.quote(rel)}?ref={commit}"
            d = api_json(url)
            data = None; src = "api_contents"
            if d.get("encoding") == "base64" and d.get("content"):
                data = base64.b64decode(d["content"])
            elif d.get("sha"):
                blob = api_json(f"https://api.github.com/repos/{SLUG}/git/blobs/{d['sha']}")
                data = base64.b64decode(blob["content"]); src = "api_blob"
            if data is None:
                raise RuntimeError("no content")
            rsha_f = hashlib.sha256(data).hexdigest()
            ok = rsha_f == local_sha
            checked.append({"path": rel, "bytes": len(data), "local_sha256": local_sha,
                            "remote_sha256": rsha_f, "match": ok, "source": src})
            if not ok:
                errs.append(f"content mismatch {rel}")
        except Exception as e:
            errs.append(f"verify error {rel}: {type(e).__name__}: {e}")
    return {"remote_verified": len(errs) == 0, "remote_commit": rsha, "checked_commit": commit,
            "errors": errs, "checked_files": checked, "checked_at": ic.now_bjt()}


def commit_and_push(rel_paths, message, key_files=()):
    rc, out, _ = git(["branch", "--show-current"], 30)
    if rc != 0 or out.strip() != BRANCH:
        raise RuntimeError(f"not on branch {BRANCH}: {out.strip()}")
    paths = [REL + "/" + x.lstrip("/") for x in rel_paths]
    existing = [p for p in paths if (REPO / p).exists()]
    if not existing:
        raise RuntimeError("no paths exist to commit")
    rc, out, err = git(["add", "--"] + existing, 600)
    if rc != 0:
        raise RuntimeError(f"git add failed: {(err or out)[-1000:]}")
    rc, staged, _ = git(["diff", "--cached", "--name-only"], 60)
    staged_files = [x.strip() for x in staged.splitlines() if x.strip()]
    bad = [f for f in staged_files if not f.startswith(REL + "/")]
    if bad:
        git(["restore", "--staged", "--"] + existing, 60)
        raise RuntimeError(f"refuse commit outside new experiment dir: {bad[:10]}")
    if not staged_files:
        head = current_head()
        rsha, _ = remote_sha()
        if rsha == head and head:
            ver = verify_remote_files(head, key_files)
            if ver.get("remote_verified"):
                return {"commit": head, "pushed": True, "remote_verified": True, "files_count": 0,
                        "skipped": "no staged changes; remote already at HEAD", "remote_commit": ver["remote_commit"],
                        "checked_files": ver["checked_files"], "time": ic.now_bjt()}
        push_err = ""
        for attempt in range(4):
            rc, out, err = git(["-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=1000",
                                "-c", "http.lowSpeedTime=60", "-c", "http.postBuffer=524288000",
                                "push", "origin", f"HEAD:{BRANCH}"], 180)
            if rc == 0:
                break
            push_err = ((err or out) or "")[-1000:]
            time.sleep(5 + attempt * 5)
        else:
            raise RuntimeError(f"git push (retry existing commit) failed non-force: {push_err}")
        ver = verify_remote_files(head, key_files)
        if not ver.get("remote_verified"):
            raise RuntimeError(f"remote verify failed: {ver['errors'][:5]}")
        return {"commit": head, "pushed": True, "remote_verified": True, "files_count": 0,
                "skipped": "no staged changes; pushed existing HEAD", "remote_commit": ver["remote_commit"],
                "checked_files": ver["checked_files"], "time": ic.now_bjt()}
    rc, out, err = git(["commit", "-m", message, "-m", "Co-Authored-By: Claude Code <noreply@anthropic.com>"], 300)
    if rc != 0:
        raise RuntimeError(f"git commit failed: {(err or out)[-1500:]}")
    commit = current_head()
    push_err = ""
    for attempt in range(4):
        rc, out, err = git(["-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=1000",
                            "-c", "http.lowSpeedTime=60", "-c", "http.postBuffer=524288000",
                            "push", "origin", f"HEAD:{BRANCH}"], 180)
        if rc == 0:
            break
        push_err = ((err or out) or "")[-1000:]
        time.sleep(5 + attempt * 5)
    else:
        raise RuntimeError(f"git push failed non-force: {push_err}")
    ver = verify_remote_files(commit, key_files)
    if not ver["remote_verified"]:
        raise RuntimeError(f"remote verify failed: {ver['errors'][:5]}")
    return {"commit": commit, "pushed": True, "remote_verified": True, "files_count": len(staged_files),
            "message": message, "remote_commit": ver["remote_commit"], "checked_files": ver["checked_files"],
            "time": ic.now_bjt()}


def stage_plan(stage: int):
    if stage == 1:
        paths = ["configs", "scripts", "tests", "data/baseline_config_audit.json", "data/controlled_variables.csv",
                 "reports/PPO_BASELINE_CONFIGURATION_AUDIT.md", "reports/SMOKE_AND_UNIT_TEST_REPORT.md",
                 "reports/IMPLEMENTATION_AND_CONTROL_AUDIT.md", "reports/UNIT_TEST_OUTPUT.txt", "README.md"]
        msg = "stage1: K11-A PPO improvement A/B/C code, configs, unit/smoke tests and baseline audit"
        keys = [f"{REL}/configs/config.json", f"{REL}/scripts/imp_common.py", f"{REL}/scripts/imp_train.py",
                f"{REL}/reports/PPO_BASELINE_CONFIGURATION_AUDIT.md", f"{REL}/data/controlled_variables.csv"]
    elif stage == 2:
        paths = ["ppo_a", "ppo_b", "ppo_c", "data/training_milestone", "reports/INTERIM_TRAINING_REPORT.md",
                 "reports/PROGRESS_LATEST.md", "STATUS.md", "progress.json", "data/training_interim_summary.json",
                 "data/training_interim_m100.csv"]
        msg = "stage2: K11-A PPO improvement interim training logs, M100 curves and progress report"
        keys = [f"{REL}/reports/INTERIM_TRAINING_REPORT.md", f"{REL}/data/training_interim_m100.csv"]
    elif stage == 3:
        paths = ["ppo_a", "ppo_b", "ppo_c", "data/training_full_summary.json", "data/training_full_stats.csv",
                 "data/training_m100_curves.csv", "data/training_m10_curves.csv", "data/ppo_updates_a.jsonl.gz",
                 "data/ppo_updates_b.jsonl.gz", "data/ppo_updates_c.jsonl.gz", "reports/TRAINING_COMPLETE_REPORT.md"]
        msg = "stage3: K11-A PPO improvement A/B/C complete 6000-episode training results"
        keys = [f"{REL}/data/training_full_summary.json", f"{REL}/reports/TRAINING_COMPLETE_REPORT.md"]
    elif stage == 4:
        paths = ["dev300", "data/dev300_all_candidates.csv", "data/dev300_selected_checkpoints.csv",
                 "data/dev300_checkpoint_audit.json", "reports/DEV300_C1_SELECTION_REPORT.md"]
        msg = "stage4: K11-A PPO improvement Dev-300 C1 candidate screening and checkpoint selection"
        keys = [f"{REL}/data/dev300_all_candidates.csv", f"{REL}/data/dev300_selected_checkpoints.csv",
                f"{REL}/reports/DEV300_C1_SELECTION_REPORT.md"]
    elif stage == 5:
        paths = ["val_seen", "data/val_seen_all_metrics.csv", "data/val_seen_task_rows.csv.gz",
                 "data/val_seen_metrics.json", "reports/VALSEEN_CLOSED_LOOP_REPORT.md"]
        msg = "stage5: K11-A PPO improvement Val-Seen 2498-task closed-loop evaluation results"
        keys = [f"{REL}/data/val_seen_all_metrics.csv", f"{REL}/reports/VALSEEN_CLOSED_LOOP_REPORT.md"]
    else:
        paths = ["configs", "scripts", "tests", "ppo_a", "ppo_b", "ppo_c", "dev300", "val_seen", "data", "plots",
                 "reports", "final_status", "K11A_PPO_ABC_FINAL_REPORT.md", "README.md", "STATUS.md", "progress.json"]
        msg = "stage6: K11-A PPO improvement final report, figures and acceptance"
        keys = [f"{REL}/K11A_PPO_ABC_FINAL_REPORT.md"]
        for extra in ("data/training_full_summary.json", "data/val_seen_all_metrics.csv",
                      "plots/fig1_four_ppo_training_curves.png", "plots/fig2_four_ppo_grouped_training_curves.png",
                      "plots/fig6_method_specific_diagnostics.png", "final_status/FINAL_STATUS.md"):
            if (REPO / REL / extra).exists():
                keys.append(f"{REL}/{extra}")
    return paths, msg, keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--message", default="")
    args = ap.parse_args()
    OPS.mkdir(parents=True, exist_ok=True)
    paths, msg, keys = stage_plan(args.stage)
    if args.message:
        msg = args.message
    res = commit_and_push(paths, msg, keys)
    res["stage"] = args.stage
    if res.get("commit"):
        try:
            p = OPS / "push_status.json"
            cur = json.loads(p.read_text()) if p.exists() else {}
            cur.update({"last_stage": args.stage, "last_commit": res.get("commit"),
                        "remote_verified": res.get("remote_verified"), "time": ic.now_bjt(),
                        "skipped": res.get("skipped")})
            cur.setdefault("stages", {})[str(args.stage)] = res
            ic.write_json_atomic(p, cur)
        except Exception:
            pass
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
