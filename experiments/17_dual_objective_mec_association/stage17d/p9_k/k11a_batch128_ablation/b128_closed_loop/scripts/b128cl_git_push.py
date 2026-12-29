#!/usr/bin/env python3
"""Selective Git commit/push helper for K11-A B128 DDQN/DQN closed-loop supplement (independent sub-experiment; only own directory).

Only stages files inside this experiment directory; never touches other
experiments' files or index entries; never force-pushes. Local commits are
linear on the shared branch. During a GitHub HTTPS git-transport outage the
helper pushes the exact local commit objects through the authenticated GitHub
Git Data REST API (blobs -> tree -> commit -> fast-forward ref update); the
resulting commit SHA is verified to equal the local commit SHA. Remote
verification uses the authenticated GitHub API and compares file SHA-256 and
the full commit tree SHA. Credentials come from the local git credential store
and are never printed or written to logs.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b128cl_common as bb

REPO = bb.REPO
ROOT = bb.ROOT
REL = str(ROOT.relative_to(REPO))
SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
BRANCH = bb.CONFIG["branch"]
API = f"https://api.github.com/repos/{SLUG}"
# Local DNS may resolve github.com to an unreachable edge IP; 20.205.243.166 was
# pinned earlier but is now unreachable as well. REST API is used as primary
# transport and git curl resolve only as fallback.
GITHUB_RESOLVE = "github.com:443:140.82.113.3"

_CRED = None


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


def _credential():
    global _CRED
    if _CRED is None:
        r = subprocess.run(["git", "credential", "fill"], cwd=str(REPO), text=True, capture_output=True,
                           input="protocol=https\nhost=github.com\n\n", timeout=30)
        if r.returncode != 0:
            raise RuntimeError("git credential fill failed for github.com")
        d = {}
        for line in r.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                d[k] = v
        if not d.get("password"):
            raise RuntimeError("no GitHub credential in local git credential store")
        _CRED = d
    return _CRED


def _auth_header():
    c = _credential()
    token = (c.get("username", "") + ":" + c.get("password", "")).encode("utf-8")
    return "Basic " + base64.b64encode(token).decode("ascii")


def api_request(method, url, payload=None, timeout=180, retries=4):
    headers = {
        "User-Agent": "citynav-k11a-b128-closed-loop",
        "Accept": "application/vnd.github+json",
        "Authorization": _auth_header(),
    }
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as e:
            eb = e.read().decode("utf-8", "replace")
            last = RuntimeError(f"GitHub API {method} {url} -> HTTP {e.code}: {eb[:300]}")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(4 + attempt * 4)
                continue
            raise last
        except Exception as e:
            last = RuntimeError(f"GitHub API {method} {url} -> {type(e).__name__}: {e}")
            if attempt < retries - 1:
                time.sleep(4 + attempt * 4)
                continue
            raise last
    raise last


def api_json(url):
    return api_request("GET", url)


def fetch_remote_head():
    try:
        d = api_json(f"{API}/git/ref/heads/{BRANCH}")
        sha = (d.get("object") or {}).get("sha")
        if sha:
            return sha
    except Exception:
        pass
    rc, out, err = git(["fetch", "origin", f"refs/heads/{BRANCH}"], 90)
    if rc != 0:
        raise RuntimeError(f"fetch remote head failed via API and git: {(err or out)[-500:]}")
    rc, out, _ = git(["rev-parse", "FETCH_HEAD"], 30)
    return out.strip() if rc == 0 else None


def _git_blob_sha(data: bytes) -> str:
    h = hashlib.sha1()
    h.update(b"blob " + str(len(data)).encode("ascii") + b"\0")
    h.update(data)
    return h.hexdigest()


def _parse_commit_ident(s):
    m = re.match(r"^(.*?) <([^>]*)> (\d+) ([+-]\d{4})$", s)
    if not m:
        raise RuntimeError(f"cannot parse git ident: {s!r}")
    name, email, ts_s, tz = m.groups()
    ts = int(ts_s)
    sign = 1 if tz[0] == "+" else -1
    off_m = sign * (int(tz[1:3]) * 60 + int(tz[3:5]))
    dt = datetime.datetime.fromtimestamp(ts, datetime.timezone(datetime.timedelta(minutes=off_m)))
    return {"name": name, "email": email, "date": dt.isoformat()}


def parse_commit_meta(commit):
    rc, out, err = git(["cat-file", "-p", commit], 60)
    if rc != 0:
        raise RuntimeError(f"git cat-file failed for {commit}: {err or out}")
    head, sep, msg = out.partition("\n\n")
    if not sep:
        raise RuntimeError(f"malformed commit object {commit}")
    tree = None
    parents = []
    author = None
    committer = None
    for line in head.splitlines():
        if line.startswith("tree "):
            tree = line[5:].strip()
        elif line.startswith("parent "):
            parents.append(line[7:].strip())
        elif line.startswith("author "):
            author = _parse_commit_ident(line[7:])
        elif line.startswith("committer "):
            committer = _parse_commit_ident(line[10:])
    if not tree or not author or not committer:
        raise RuntimeError(f"incomplete commit metadata {commit}")
    return tree, parents, author, committer, msg


def _diff_name_status(parent, commit):
    rc, out, err = git(["diff-tree", "--no-commit-id", "-r", "--name-status", "-z", parent, commit], 120)
    if rc != 0:
        raise RuntimeError(f"git diff-tree failed: {err or out}")
    toks = out.split("\0")
    entries = []
    i = 0
    while i < len(toks):
        st = toks[i]
        i += 1
        if not st:
            continue
        code = st[0]
        if code in ("R", "C"):
            if i + 1 >= len(toks):
                raise RuntimeError("malformed diff-tree rename record")
            old_p = toks[i]
            new_p = toks[i + 1]
            i += 2
            if code == "R":
                entries.append(("D", old_p))
            entries.append(("A", new_p))
        else:
            if i >= len(toks):
                raise RuntimeError("malformed diff-tree record")
            path = toks[i]
            i += 1
            entries.append((code, path))
    return entries


def api_push_local_commit(commit):
    """Push the exact local commit object(s) to the branch via GitHub Git Data API.

    Requires fast-forward from the current remote branch head to local HEAD and
    refuses any changed path outside this experiment directory. Verifies every
    created blob/tree/commit SHA equals the local object SHA, then updates the
    branch ref with force=false. Returns metadata about uploaded paths.
    """
    rhead = fetch_remote_head()
    if not rhead:
        raise RuntimeError("cannot determine remote head")
    if rhead == commit:
        return {"method": "github_git_data_api", "commit": commit, "remote_head": commit,
                "note": "already_remote", "uploaded_paths": [], "updated_ref": False}
    rc, _, _ = git(["cat-file", "-e", f"{rhead}^{{commit}}"], 30)
    if rc != 0:
        raise RuntimeError(f"remote head {rhead} not present in local object store; refusing non-linear API push")
    rc, _, err = git(["merge-base", "--is-ancestor", rhead, commit], 30)
    if rc != 0:
        raise RuntimeError(f"non-fast-forward API push refused: {rhead} is not ancestor of {commit}")
    rc, out, err = git(["rev-list", "--reverse", f"{rhead}..{commit}"], 60)
    if rc != 0:
        raise RuntimeError(f"git rev-list failed: {err or out}")
    commits = [x.strip() for x in out.splitlines() if x.strip()]
    if not commits or commits[-1] != commit:
        raise RuntimeError(f"unexpected commit range from {rhead} to {commit}: {commits}")
    parent = rhead
    uploaded = []
    for idx, c in enumerate(commits):
        rc, out, _ = git(["rev-parse", f"{c}^"], 30)
        par = out.strip() if rc == 0 else None
        if par != parent:
            raise RuntimeError(f"commit {c} parent {par} != expected {parent}")
        rc, out, _ = git(["rev-parse", f"{parent}^{{tree}}"], 30)
        parent_tree = out.strip()
        if idx == 0:
            pcomm = api_json(f"{API}/git/commits/{rhead}")
            if (pcomm.get("tree") or {}).get("sha") != parent_tree:
                raise RuntimeError(f"remote parent tree mismatch for {rhead}")
        entries = _diff_name_status(parent, c)
        tree_entries = []
        for status, path in entries:
            if not path.startswith(REL + "/"):
                raise RuntimeError(f"refuse API push of path outside experiment dir: {path}")
            if status == "D":
                tree_entries.append({"path": path, "mode": "100644", "type": "blob", "sha": None})
                continue
            if status not in ("A", "M", "T"):
                raise RuntimeError(f"unsupported git diff status {status} for {path}")
            rc, ls, _ = git(["ls-tree", "-z", c, "--", path], 30)
            if rc != 0 or not ls:
                raise RuntimeError(f"git ls-tree failed for {path} at {c}")
            meta = ls.split("\t", 1)[0]
            mode, typ, local_blob = meta.split()
            if typ != "blob":
                raise RuntimeError(f"unsupported non-blob path {path} type {typ}")
            data = (REPO / path).read_bytes()
            bsha = _git_blob_sha(data)
            if bsha != local_blob:
                raise RuntimeError(f"local blob sha mismatch for {path}: {bsha} != {local_blob}")
            resp = api_request("POST", f"{API}/git/blobs",
                               {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64"},
                               timeout=600)
            if resp.get("sha") != local_blob:
                raise RuntimeError(f"remote blob sha mismatch for {path}: {resp.get('sha')} != {local_blob}")
            tree_entries.append({"path": path, "mode": mode, "type": "blob", "sha": resp["sha"]})
            uploaded.append({"path": path, "bytes": len(data), "blob_sha": resp["sha"]})
        tpayload = {"base_tree": parent_tree}
        if tree_entries:
            tpayload["tree"] = tree_entries
        tresp = api_request("POST", f"{API}/git/trees", tpayload, timeout=180)
        rc, out, _ = git(["rev-parse", f"{c}^{{tree}}"], 30)
        local_tree = out.strip()
        if tresp.get("sha") != local_tree:
            raise RuntimeError(f"remote tree sha mismatch for {c}: {tresp.get('sha')} != {local_tree}")
        tree, parents, author, committer, msg = parse_commit_meta(c)
        if tree != local_tree or parents != [parent]:
            raise RuntimeError(f"local commit metadata inconsistent for {c}")
        cpayload = {"message": msg, "tree": tree, "parents": [parent],
                    "author": author, "committer": committer}
        cresp = api_request("POST", f"{API}/git/commits", cpayload, timeout=120)
        if cresp.get("sha") != c:
            raise RuntimeError(f"remote commit sha mismatch for {c}: got {cresp.get('sha')}")
        parent = c
    resp = api_request("PATCH", f"{API}/git/refs/heads/{BRANCH}", {"sha": commit, "force": False}, timeout=60)
    got = (resp.get("object") or {}).get("sha")
    if got != commit:
        raise RuntimeError(f"ref update did not land on {commit}: got {got}")
    return {"method": "github_git_data_api", "commit": commit, "remote_head": commit,
            "note": f"pushed {len(commits)} commit(s) via GitHub Git Data API (exact SHA verified)",
            "uploaded_paths": uploaded, "updated_ref": True}


def verify_remote_files(commit, key_files):
    rhead = None
    errs = []
    try:
        rhead = fetch_remote_head()
    except Exception as e:
        errs.append(f"cannot fetch remote head: {type(e).__name__}: {e}")
    tree_match = None
    if not rhead:
        errs.append("no remote head")
    else:
        ancestry_ok = False
        if rhead == commit:
            ancestry_ok = True
        else:
            rc, _, _ = git(["merge-base", "--is-ancestor", commit, rhead], 30)
            if rc == 0:
                ancestry_ok = True
            else:
                try:
                    cmp_ = api_json(f"{API}/compare/{commit}...{rhead}")
                    st = cmp_.get("status")
                    behind = int(cmp_.get("behind_by", 0) or 0)
                    ancestry_ok = st in ("ahead", "identical") and behind == 0
                except Exception as e:
                    errs.append(f"cannot verify ancestry via API: {type(e).__name__}: {e}")
        if not ancestry_ok:
            errs.append(f"local commit {commit} not present in remote history {rhead}")
    try:
        cd = api_json(f"{API}/git/commits/{commit}")
        rc, out, _ = git(["rev-parse", f"{commit}^{{tree}}"], 30)
        local_tree = out.strip() if rc == 0 else None
        tree_match = bool(local_tree and (cd.get("tree") or {}).get("sha") == local_tree)
        if not tree_match:
            errs.append(f"remote commit tree mismatch for {commit}")
    except Exception as e:
        errs.append(f"remote commit tree check error: {type(e).__name__}: {e}")
    ref = commit
    checked = []
    for rel in key_files:
        p = REPO / rel
        if not p.exists():
            errs.append(f"local missing {rel}"); continue
        local_sha = bb.sha256_file(p)
        try:
            url = f"{API}/contents/{urllib.parse.quote(rel)}?ref={ref}"
            d = api_json(url)
            data = None; src = "api_contents"
            if d.get("encoding") == "base64" and d.get("content"):
                data = base64.b64decode(d["content"])
            elif d.get("sha"):
                blob = api_json(f"{API}/git/blobs/{d['sha']}")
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
            "tree_match": tree_match, "errors": errs, "checked_files": checked, "checked_at": bb.now_bjt()}


def expand_key_files(key_files):
    """Expand local key file/dir paths to repo-relative file paths (for git add + verification)."""
    out = []
    seen = set()
    for k in key_files:
        rk = str(k).replace("\\", "/")
        if rk.startswith(REL + "/"):
            lp = REPO / rk
        else:
            # experiment-relative key must resolve inside experiment dir first; top-level repo dirs
            # like configs/scripts/reports must not shadow the experiment's same-named directories.
            lp = (ROOT / rk) if (ROOT / rk).exists() else (REPO / rk)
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
        # Primary transport: authenticated GitHub Git Data API (creates exact local
        # commit object on GitHub and fast-forwards the branch). Fallback: git push.
        push_method = None
        api_err = ""
        try:
            api_push_local_commit(commit)
            push_method = "github_git_data_api"
        except Exception as e:
            api_err = f"{type(e).__name__}: {e}"[-800:]
            push_ok = False
            push_err = ""
            for pa in range(2):
                rc, out, err = git(["-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=1000",
                                    "-c", "http.lowSpeedTime=60", "-c", "http.postBuffer=524288000",
                                    "push", "origin", f"HEAD:{BRANCH}"], 180)
                if rc == 0:
                    push_ok = True; break
                push_err = ((err or out) or "")[-1000:]
                time.sleep(5 + pa * 5)
            if push_ok:
                push_method = "git_push"
            else:
                ver0 = verify_remote_files(commit, verify_paths)
                if ver0["remote_verified"]:
                    return {"commit": commit, "pushed": True, "remote_verified": True,
                            "files_count": len(staged_files), "message": message,
                            "remote_commit": ver0["remote_commit"], "tree_match": ver0.get("tree_match"),
                            "checked_files": ver0["checked_files"],
                            "push_method": "verified_remote_existing",
                            "note": "commit already present in remote history and verified via authenticated API",
                            "api_error": api_err, "push_error": push_err, "time": bb.now_bjt()}
                time.sleep(5 + attempt * 5); continue
        ver = verify_remote_files(commit, verify_paths)
        if ver["remote_verified"]:
            return {"commit": commit, "pushed": True, "remote_verified": True,
                    "files_count": len(staged_files), "message": message,
                    "remote_commit": ver["remote_commit"], "tree_match": ver.get("tree_match"),
                    "checked_files": ver["checked_files"], "push_method": push_method,
                    "api_error": api_err if api_err else None,
                    "time": bb.now_bjt(), "attempt": attempt + 1}
        time.sleep(5 + attempt * 5)
    raise RuntimeError(f"K11-A-B128-Closed-Loop git push failed after {max_attempts} attempts")


def commit_and_push(message, key_files, max_attempts=5, verify_files=None):
    """Serialize git commits with the running Baseline-Final helper.

    Both experiments publish to the same git branch; the Baseline helper locks
    its own logs/git_push.lock, so this helper acquires that shared coordination
    lock first (read-only coordination; never modifies Baseline files), then its
    own lock, and releases both after commit/push/verification.
    """
    import fcntl
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    base=Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k")
    shared_paths=[base/"k11a_baseline_final/logs/git_push.lock",base/"k11a_task_scale_1500_and_c1_6000/logs/git_push.lock",base/"k11a_batch128_ablation/logs/git_push.lock"]
    shared_lfs=[]
    for sp in shared_paths:
        if sp.parent.exists():
            f=open(sp,"a+")
            try: fcntl.flock(f,fcntl.LOCK_EX)
            except Exception: pass
            shared_lfs.append(f)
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
        for shared_lf in reversed(shared_lfs):
            try:
                fcntl.flock(shared_lf, fcntl.LOCK_UN)
            except Exception:
                pass
            shared_lf.close()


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
    for sp in (bb.OPS / "push_status.json", ROOT / "logs" / "git_push_status.json"):
        prev = {}
        try:
            prev = json.loads(sp.read_text())
        except Exception:
            prev = {}
        stages = dict(prev.get("stages") or {})
        stages[str(args.stage)] = res
        bb.write_json_atomic(sp, {"last_stage": args.stage, "last_commit": res["commit"],
                                  "remote_verified": True, "time": bb.now_bjt(),
                                  "stages": stages})
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
