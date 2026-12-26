#!/usr/bin/env python3
"""Selective Git commit/push helper for K11-A-NetDepth-FixedLR (independent of PPO helper).

Only stages files inside this experiment directory; never touches other
experiments' files or index entries; never force-pushes. Local commits are
linear on the shared branch, so if another own experiment pushes first, this
helper retries and verifies that its commit is present in remote history and
that key file contents match via GitHub API.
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
import nd_common as fc

REPO = fc.REPO
ROOT = fc.ROOT
REL = str(ROOT.relative_to(REPO))
SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
BRANCH = fc.CONFIG["branch"]
# Local DNS may resolve github.com to an unreachable edge IP; pin a verified working
# GitHub HTTPS edge IP for git transport commands only (REST API continues via api.github.com).
GITHUB_RESOLVE = "github.com:443:20.205.243.166"


def git(args, timeout=300):
    args = ["-c", f"http.curloptResolve={GITHUB_RESOLVE}"] + list(args)
    try:
        r = subprocess.run(["git"] + args, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return 124, out, (err + f"\nGIT_TIMEOUT after {timeout}s: git " + " ".join(args))[-1500:]


def current_head():
    rc, out, _ = git(["rev-parse", "HEAD"], 30)
    return out.strip() if rc == 0 else None


def fetch_remote_head():
    rc, out, err = git(["fetch", "origin", f"refs/heads/{BRANCH}"], 300)
    if rc != 0:
        raise RuntimeError(f"fetch failed: {(err or out)[-800:]}")
    rc, out, _ = git(["rev-parse", "FETCH_HEAD"], 30)
    return out.strip() if rc == 0 else None


def api_json(url):
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "citynav-k11a-netdepth-fixedlr",
                                                       "Accept": "application/vnd.github+json"})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last = e; time.sleep(3 + attempt * 3)
    raise last


def verify_remote_files(commit, key_files):
    rhead = fetch_remote_head()
    errs = []
    if not rhead:
        errs.append("no remote head")
    else:
        rc, _, _ = git(["merge-base", "--is-ancestor", commit, rhead], 30)
        if rc != 0:
            errs.append(f"local commit {commit} not present in remote history {rhead}")
    ref = rhead or commit
    checked = []
    for rel in key_files:
        p = REPO / rel
        if not p.exists():
            errs.append(f"local missing {rel}"); continue
        local_sha = fc.sha256_file(p)
        try:
            url = f"https://api.github.com/repos/{SLUG}/contents/{urllib.parse.quote(rel)}?ref={ref}"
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
                            "remote_sha256": rsha_f, "match": ok, "source": src, "remote_ref": ref})
            if not ok:
                errs.append(f"content mismatch {rel}")
        except Exception as e:
            errs.append(f"verify error {rel}: {type(e).__name__}: {e}")
    return {"remote_verified": len(errs) == 0, "remote_commit": rhead, "local_commit": commit,
            "errors": errs, "checked_files": checked, "checked_at": fc.now_bjt()}


def expand_key_files(key_files):
    """Expand local key file/dir paths to repo-relative file paths (for git add + verification)."""
    out = []
    seen = set()
    for k in key_files:
        rk = str(k).replace("\\", "/")
        if rk.startswith(REL + "/"):
            lp = REPO / rk
        else:
            lp = REPO / rk if (REPO / rk).exists() else (ROOT / rk)
        if lp.is_dir():
            for p in sorted(lp.rglob("*")):
                if p.is_file():
                    if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                        continue
                    rel_p = str(p.relative_to(REPO)).replace("\\", "/")
                    if rel_p not in seen:
                        seen.add(rel_p); out.append(rel_p)
        elif lp.exists():
            rel_p = str(lp.relative_to(REPO)).replace("\\", "/")
            if rel_p not in seen:
                seen.add(rel_p); out.append(rel_p)
    if not out:
        raise RuntimeError(f"no existing key files to stage: {key_files}")
    bad_keys = [p for p in out if not p.startswith(REL + "/")]
    if bad_keys:
        raise RuntimeError(f"refuse key path outside experiment dir: {bad_keys[:10]}")
    return out


def _commit_and_push_impl(message, key_files, max_attempts=5, verify_files=None):
    rc, out, _ = git(["branch", "--show-current"], 30)
    if rc != 0 or out.strip() != BRANCH:
        raise RuntimeError(f"not on branch {BRANCH}: {out.strip()}")
    paths = expand_key_files(key_files)
    verify_paths = expand_key_files(verify_files) if verify_files else paths
    for attempt in range(max_attempts):
        rc, out, err = git(["add", "--"] + paths, 600)
        if rc != 0:
            if "index.lock" in (err or ""):
                time.sleep(5 + attempt * 3); continue
            raise RuntimeError(f"git add failed: {(err or out)[-1000:]}")
        rc, staged, _ = git(["diff", "--cached", "--name-only"], 60)
        staged_files = [x.strip() for x in staged.splitlines() if x.strip()]
        if staged_files:
            bad = [f for f in staged_files if not f.startswith(REL + "/")]
            if bad:
                # unstage only our paths
                git(["restore", "--staged", "--"] + paths, 60)
                raise RuntimeError(f"refuse commit outside experiment dir (pre-staged): {bad[:10]}")
            bad_sel = [f for f in staged_files if f not in set(paths)]
            if bad_sel:
                git(["restore", "--staged", "--"] + paths, 60)
                raise RuntimeError(f"non-selected files staged under experiment dir: {bad_sel[:10]}")
        if staged_files:
            rc, out, err = git(["commit", "-m", message + "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], 300)
            if rc != 0:
                if "index.lock" in (err or ""):
                    time.sleep(5 + attempt * 3); continue
                raise RuntimeError(f"git commit failed: {(err or out)[-1500:]}")
        commit = current_head()
        # push (non-force); retry push on transient errors/races
        push_ok = False; push_err = ""
        for pa in range(4):
            rc, out, err = git(["-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=1000",
                                "-c", "http.lowSpeedTime=60", "-c", "http.postBuffer=524288000",
                                "push", "origin", f"HEAD:{BRANCH}"], 900)
            if rc == 0:
                push_ok = True; break
            push_err = ((err or out) or "")[-1000:]
            time.sleep(5 + pa * 5)
        if not push_ok:
            # might be non-fast-forward because another own experiment pushed after our local commit;
            # verify our commit is in remote history and contents match
            ver0 = verify_remote_files(commit, verify_paths)
            if ver0["remote_verified"]:
                return {"commit": commit, "pushed": True, "remote_verified": True,
                        "files_count": len(staged_files), "message": message,
                        "remote_commit": ver0["remote_commit"], "checked_files": ver0["checked_files"],
                        "note": "push rejected but commit/content verified in remote history via ancestry+API",
                        "push_error": push_err, "time": fc.now_bjt()}
            time.sleep(5 + attempt * 5); continue
        ver = verify_remote_files(commit, verify_paths)
        if ver["remote_verified"]:
            return {"commit": commit, "pushed": True, "remote_verified": True,
                    "files_count": len(staged_files), "message": message,
                    "remote_commit": ver["remote_commit"], "checked_files": ver["checked_files"],
                    "time": fc.now_bjt(), "attempt": attempt + 1}
        time.sleep(5 + attempt * 5)
    raise RuntimeError(f"K11-A-NetDepth-FixedLR git push failed after {max_attempts} attempts")


def commit_and_push(message, key_files, max_attempts=5, verify_files=None):
    import fcntl
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    lf = open(ROOT / "logs" / "git_push.lock", "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX)
        return _commit_and_push_impl(message, key_files, max_attempts=max_attempts, verify_files=verify_files)
    finally:
        try:
            fcntl.flock(lf, fcntl.LOCK_UN)
        except Exception:
            pass
        lf.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--message", required=True)
    ap.add_argument("--key", action="append", default=[])
    ap.add_argument("--verify-key", action="append", default=[])
    args = ap.parse_args()
    def fmt(k):
        k = str(k).lstrip("/")
        return k if k.startswith(REL + "/") else f"{REL}/{k}"
    keys = [fmt(k) for k in args.key] if args.key else [
        fmt("configs/config.json"), fmt("README.md")]
    vkeys = [fmt(k) for k in args.verify_key] if args.verify_key else None
    res = commit_and_push(args.message, keys, verify_files=vkeys)
    res["stage"] = args.stage
    for sp in (fc.OPS / "push_status.json", ROOT / "logs" / "git_push_status.json"):
        prev = {}
        try:
            prev = json.loads(sp.read_text())
        except Exception:
            prev = {}
        stages = dict(prev.get("stages") or {})
        stages[str(args.stage)] = res
        fc.write_json_atomic(sp, {"last_stage": args.stage, "last_commit": res["commit"],
                                  "remote_verified": True, "time": fc.now_bjt(),
                                  "stages": stages})
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
