#!/usr/bin/env python3
"""EXT7000 autonomous staged publication finalizer.

Stages:
  stage3_{algo}: per-algorithm K10-A/K11-A Episode-7000 completion (verified histories,
                 compressed merged 7000 histories + training logs, checkpoint SHA manifests)
  stage4: all-10 verification + config audit refresh + full stats + 7 figures + convergence/K10-A vs K11-A reports
  stage5: final Chinese report + completion manifest + final status snapshot
  metadata: record result commit SHA, GitHub links, remote verification; push and verify non-force
No force push; only files under the EXT7000 directory are staged.
"""
from __future__ import annotations
import argparse, base64, csv, fcntl, gzip, hashlib, json, math, os, shutil, signal, subprocess, sys, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext7000_common as ec

ROOT = ec.ROOT; REPO = ec.REPO; LOGD = ec.SERVER_LOG_DIR
REL = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000"
BRANCH = "exp/citynav-mec-fixed50m-topdown"
REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
ALGOS = ec.ALGOS; EXPS = ["K10-A", "K11-A"]; QUEUE = ec.QUEUE_ORDER
STAGES_P = LOGD / "ext7000_git_stages.json"
LOCK_P = LOGD / "ext7000_finalize.lock"
FIN_MARK = LOGD / "FINAL_EXT7000_PUBLISHED"
DATA = ROOT / "data"


def log(msg):
    line = f"[{ec.now_bjt()}] {msg}"
    try:
        with open(LOGD / "finalize.log", "a", encoding="utf-8") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)


def run(cmd, cwd=ROOT, timeout=900, env=None):
    e = os.environ.copy(); e["PYTHONDONTWRITEBYTECODE"] = "1"
    if env: e.update(env)
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout, env=e)


def git_out(args, cwd=REPO, timeout=90):
    r = run(["git"] + args, cwd=cwd, timeout=timeout)
    return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()


def init_stages():
    if STAGES_P.exists():
        try: return json.loads(STAGES_P.read_text())
        except Exception: pass
    st = {}
    rc, out, _ = git_out(["log", "--format=%H %s", "-100"])
    for ln in out.splitlines():
        parts = ln.split(" ", 1)
        if len(parts) < 2: continue
        h, msg = parts
        for key, marker in [("stage1", "EXT7000 stage1:"), ("stage2", "EXT7000 stage2:")]:
            if marker in msg and key not in st: st[key] = {"commit": h, "time": ec.now_bjt(), "note": "discovered from git log"}
        for a in ALGOS:
            marker = f"EXT7000 stage3: {a.upper()} "
            if marker in msg and f"stage3_{a}" not in st: st[f"stage3_{a}"] = {"commit": h, "time": ec.now_bjt(), "note": "discovered"}
        for key, marker in [("stage4", "EXT7000 stage4:"), ("stage5", "EXT7000 stage5:")]:
            if marker in msg and key not in st: st[key] = {"commit": h, "time": ec.now_bjt(), "note": "discovered"}
    return st


def missing_stages(stages):
    miss = ["stage1", "stage2"] + [f"stage3_{a}" for a in ALGOS] + ["stage4", "stage5"]
    return [k for k in miss if not (stages.get(k) or {}).get("commit")]


def save_stages(stages):
    ec.atomic_json(STAGES_P, stages)
    rc, head, _ = git_out(["rev-parse", "HEAD"])
    push = {}
    try: push = json.loads((LOGD / "git_push_status.json").read_text())
    except Exception: pass
    st_names = {k: (v.get("commit")[:12] if isinstance(v, dict) and v.get("commit") else None) for k, v in stages.items() if isinstance(v, dict) and v.get("commit")}
    status = {"latest_commit": push.get("last_success_commit") or head, "local_head": head,
              "last_push_time": push.get("last_success_time"), "push_success": push.get("last_success"),
              "remote_commit": push.get("remote_commit"), "stages": st_names,
              "pushed_results": [f"{k}:{v}" for k, v in st_names.items() if v],
              "missing_stages": missing_stages(stages), "updated_at": ec.now_bjt()}
    ec.atomic_json(LOGD / "ext7000_git_status.json", status)


def push_and_wait(commit, timeout_sec=300):
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        r = run(["git", "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=0", "-c", "http.lowSpeedTime=999999",
                 "-c", "http.postBuffer=524288000", "push", "origin", f"HEAD:{BRANCH}"], cwd=REPO, timeout=240)
        if r.returncode == 0:
            rc, ls, _ = git_out(["ls-remote", "origin", f"refs/heads/{BRANCH}"], timeout=60)
            if rc == 0 and ls.strip() and ls.split()[0] == commit:
                log(f"PUSH_OK {commit[:12]}"); return True
        else:
            log(f"push attempt failed rc={r.returncode}: {((r.stderr or r.stdout) or '')[-220:].replace(chr(10), ' ')}")
        time.sleep(10)
    log(f"PUSH_TIMEOUT {commit[:12]}")
    return False


def commit_stage(tag, msg, paths, stages, allow_empty=False, push_timeout=300):
    if (stages.get(tag) or {}).get("commit") and not (stages.get(tag) or {}).get("pending"):
        log(f"{tag} already committed {stages[tag]['commit'][:12]}"); return stages[tag]["commit"]
    rc, st, _ = git_out(["diff", "--cached", "--name-only"])
    if any(x.strip() for x in st.splitlines()):
        pre = [x.strip() for x in st.splitlines() if x.strip()]
        log(f"{tag} cleaning pre-existing staged files {pre[:5]}")
        run(["git", "reset", "--"] + pre, cwd=REPO, timeout=120)
    rels = []
    for p in paths:
        full = ROOT / p
        if full.is_file(): rels.append(f"{REL}/{p}")
        elif full.is_dir():
            for q in sorted(full.rglob("*")):
                if q.is_file():
                    rr = str(q.relative_to(ROOT))
                    if "__pycache__" in rr or rr.endswith(".pyc") or rr.endswith(".tmp") or ".tmp." in rr: continue
                    rels.append(f"{REL}/{rr}")
        else:
            log(f"{tag} path missing skipped: {p}")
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
    if bad: log(f"{tag} skipped large/forbidden {bad[:8]}")
    if skipped: log(f"{tag} skipped ignored {skipped[:5]} count={len(skipped)}")
    if not good:
        if not allow_empty: log(f"{tag} no eligible paths"); return None
        rc, head, _ = git_out(["rev-parse", "HEAD"])
        stages[tag] = {"commit": head, "time": ec.now_bjt(), "files": 0, "tag": tag}; save_stages(stages); return head
    r = run(["git", "add", "-f", "--"] + good, cwd=REPO, timeout=900)
    if r.returncode != 0:
        log(f"{tag} git add failed {r.stderr[-300:]}"); return None
    rc, staged, _ = git_out(["diff", "--cached", "--name-only"], timeout=120)
    staged_l = [x.strip() for x in staged.splitlines() if x.strip()]
    outside = [x for x in staged_l if not x.startswith(REL + "/")]
    if outside:
        run(["git", "reset", "--"] + outside, cwd=REPO); log(f"{tag} ABORT staged outside {outside[:3]}"); return None
    if not staged_l:
        log(f"{tag} nothing staged"); rc, head, _ = git_out(["rev-parse", "HEAD"])
        stages[tag] = {"commit": head, "time": ec.now_bjt(), "files": 0, "tag": tag}; save_stages(stages); return head
    c = run(["git", "commit", "-m", msg + "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], cwd=REPO, timeout=900)
    if c.returncode != 0:
        log(f"{tag} commit failed {c.stdout[-300:]} {c.stderr[-400:]}"); return None
    rc, head, _ = git_out(["rev-parse", "HEAD"])
    stages[tag] = {"commit": head, "time": ec.now_bjt(), "files": len(staged_l), "tag": tag}
    save_stages(stages); log(f"{tag}: COMMITTED {head} files={len(staged_l)}")
    push_and_wait(head, timeout_sec=push_timeout); save_stages(stages)
    return head


def gzip_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(src, "rb") as fi, gzip.GzipFile(filename="", mode="wb", fileobj=open(tmp, "wb"), compresslevel=6, mtime=0) as fo:
        while True:
            b = fi.read(1 << 20)
            if not b: break
            fo.write(b)
    os.replace(tmp, dst)
    return ec.sha256_file(dst)


def _read_manifest(tid):
    p = ROOT / "manifests" / f"EXT7000_{tid}_ARTIFACT_MANIFEST.json"
    if not p.exists(): return None
    try: return json.loads(p.read_text())
    except Exception: return None


def verify_task(tid, exp, algo, check_final_ckpt_torch=False):
    """Independent verification of one completed task's history/checkpoint/manifest/reward."""
    res = {"task_id": tid, "experiment": exp, "algorithm": algo, "checks": {}, "errors": [], "verified": False}
    def chk(name, ok, detail=""):
        res["checks"][name] = bool(ok)
        if not ok: res["errors"].append(f"{name}: {detail}")
    d = ec.task_dir(exp, algo)
    chk("DONE_exists", (d / "DONE").exists(), str(d / "DONE"))
    h1 = d / "history_1_7000.jsonl"; h5 = d / "history_5001_7000.jsonl"; hl = d / "history.jsonl"
    chk("history_1_7000_exists", h1.exists(), str(h1))
    if not h1.exists():
        return res
    # load lines as bytes and rows
    try:
        final_lines = h1.read_bytes().splitlines(keepends=True)
        rows = [json.loads(l) for l in final_lines]
        eps = [int(r.get("episode")) for r in rows]
        chk("history_1_7000_rows_7000", len(rows) == 7000, f"rows={len(rows)}")
        chk("episodes_contiguous_1_7000", eps == list(range(1, 7001)), f"first={eps[:2]} last={eps[-2:]}")
        # original history byte-exact first 5000
        orig_h = ec.original_history(exp, algo)
        orig_hb = orig_h.read_bytes()
        orig_lines = orig_hb.splitlines(keepends=True)
        chk("original_history_5000_rows", len(orig_lines) == 5000, f"orig rows={len(orig_lines)}")
        chk("first_5000_lines_byte_exact_to_original", final_lines[:5000] == orig_lines, "byte mismatch in first 5000 lines")
        res["first_5000_lines_sha256"] = hashlib.sha256(b"".join(final_lines[:5000])).hexdigest()
        chk("history_5001_7000_exists", h5.exists(), str(h5))
        if h5.exists():
            h5_lines = h5.read_bytes().splitlines(keepends=True)
            h5_eps = [int(json.loads(l).get("episode")) for l in h5_lines]
            chk("history_5001_7000_rows_2000", len(h5_lines) == 2000, f"rows={len(h5_lines)}")
            chk("history_5001_7000_episodes_5001_7000", h5_eps == list(range(5001, 7001)), "episode range mismatch")
            chk("history_5001_7000_equals_final_suffix", h5_lines == final_lines[5000:], "suffix mismatch")
        # training state / summary
        ts = json.loads((d / "training_state.json").read_text())
        chk("training_state_episode_7000", int(ts.get("episode", -1)) == 7000, str(ts.get("episode")))
        summ = json.loads((d / "training_summary.json").read_text()) if (d / "training_summary.json").exists() else {}
        res["training_summary"] = {k: summ.get(k) for k in ["episode", "final_episode", "episodes", "state_dim", "seed", "max_reward_identity_diff", "zero_service_count", "n_updates"]}
        if summ: chk("training_summary_final_episode_7000", int(summ.get("final_episode", summ.get("episode", -1))) == 7000, str(summ.get("final_episode")))
        # reward consistency on all 7000 rows
        max_id_err = 0.0; max_recomp = 0.0; max_comp = 0.0; n_zs = 0; n_succ = 0; n_fail = 0
        for r in rows:
            if r.get("success"): n_succ += 1
            else: n_fail += 1
            if r.get("zero_service_task"): n_zs += 1
            for k in ("reward_identity_abs_err", "reward_consistency_error"):
                v = r.get(k)
                if v is not None and isinstance(v, (int, float)) and math.isfinite(v): max_id_err = max(max_id_err, abs(float(v)))
            if not r.get("zero_service_task"):
                L = r.get("avg_single_step_latency_ms"); rw = r.get("actual_episode_reward")
                if L is not None and rw is not None:
                    expect = 0.1 * (1.0 if r.get("success") else 0.0) + 0.9 * (1.0 - float(L) / 400.0)
                    max_recomp = max(max_recomp, abs(float(rw) - expect))
            cs, cl = r.get("success_reward_component"), r.get("latency_reward_component")
            rw = r.get("actual_episode_reward")
            if cs is not None and cl is not None and rw is not None:
                max_comp = max(max_comp, abs(float(rw) - (float(cs) + float(cl))))
        res["reward_consistency"] = {"rows_checked": len(rows), "success_rows": n_succ, "failure_rows": n_fail, "zero_service_task_rows": n_zs,
                                     "max_abs_reward_identity_field_err": max_id_err,
                                     "max_abs_recomp_0.1S+0.9(1-L/400)_err": max_recomp,
                                     "max_abs_component_sum_err": max_comp}
        chk("reward_identity_error_small", max_id_err <= 1e-9, f"{max_id_err}")
        chk("reward_recompute_formula_match", max_recomp <= 1e-9, f"{max_recomp}")
        chk("reward_component_sum_match", max_comp <= 1e-9, f"{max_comp}")
        # original files unchanged vs resume audit baseline
        try:
            audit = json.loads((ROOT / "diagnostics/ext7000_resume_audit.json").read_text())
            at = {t["task_id"]: t for t in audit["tasks"]}[tid]
            orig_ck = ec.original_checkpoint(exp, algo); orig_cfg = ec.ORIG_ROOT[exp][algo] / "effective_config.json"
            ock_sha = ec.sha256_file(orig_ck); oh_sha = ec.sha256_file(orig_h); ocf_sha = ec.sha256_file(orig_cfg)
            chk("original_checkpoint_sha_unchanged", ock_sha == at["checkpoint_sha256"], f"{ock_sha} vs {at['checkpoint_sha256']}")
            chk("original_history_sha_unchanged", oh_sha == at["history_sha256"], f"{oh_sha} vs {at['history_sha256']}")
            chk("original_config_sha_unchanged", ocf_sha == at["original_config_sha256"], f"{ocf_sha} vs {at['original_config_sha256']}")
            res["original_checkpoint_sha256"] = ock_sha; res["original_history_sha256"] = oh_sha
        except Exception as e:
            chk("original_audit_baseline_loaded", False, f"{type(e).__name__}: {e}")
        # manifest and all listed artifacts SHA
        man = _read_manifest(tid)
        chk("task_artifact_manifest_exists", man is not None, str(_read_manifest(tid)))
        if man:
            chk("manifest_rows_7000", int(man.get("history_1_7000_rows", 0)) == 7000, str(man.get("history_1_7000_rows")))
            chk("manifest_first5000_exact", bool(man.get("first_5000_lines_preserved_exact")), "false")
            bad_art = []; missing_art = []
            for a in man.get("artifacts", []):
                p = Path(a.get("path", "")); sha = a.get("sha256")
                if not p.exists(): missing_art.append(str(p)); continue
                if sha and ec.sha256_file(p) != sha: bad_art.append(f"{p}: {ec.sha256_file(p)} != {sha}")
            chk("manifest_artifacts_all_present", len(missing_art) == 0, str(missing_art[:5]))
            chk("manifest_artifacts_sha_match", len(bad_art) == 0, str(bad_art[:5]))
            # milestones
            ms = []
            for epn in [5500, 6000, 6500, 7000]:
                p = d / f"stage_{epn}.pt"; m2 = d / "checkpoints" / f"milestone_{epn}.pt"
                ms.append({"episode": epn, "stage_path": str(p), "stage_exists": p.exists(),
                           "milestone_path": str(m2), "milestone_exists": m2.exists(),
                           "stage_sha256": ec.sha256_file(p) if p.exists() else None,
                           "same_as_milestone": (p.exists() and m2.exists() and ec.sha256_file(p) == ec.sha256_file(m2))})
            res["milestones"] = ms
            chk("milestones_5500_6000_6500_7000_present", all(x["stage_exists"] and x["milestone_exists"] and x["same_as_milestone"] for x in ms), str([x["episode"] for x in ms if not x["stage_exists"]]))
            lastp = d / "last.pt"; prevp = d / "prev.pt"
            chk("last_pt_present", lastp.exists(), str(lastp)); chk("prev_pt_present", prevp.exists(), str(prevp))
            if lastp.exists() and (d / "stage_7000.pt").exists():
                chk("last_pt_equals_stage_7000", ec.sha256_file(lastp) == ec.sha256_file(d / "stage_7000.pt"), "sha mismatch")
            if lastp.exists():
                res["final_last_pt_sha256"] = ec.sha256_file(lastp)
                res["final_last_pt_size"] = lastp.stat().st_size
            if check_final_ckpt_torch and lastp.exists():
                try:
                    import torch
                    ck = torch.load(str(lastp), map_location="cpu", weights_only=False)
                    info = {"episode": ck.get("episode"), "algorithm": ck.get("algorithm"),
                            "experiment": ck.get("experiment"), "config_name": ck.get("config_name"),
                            "variant": ck.get("variant"), "k11_variant": ck.get("k11_variant"),
                            "alpha": ck.get("alpha"), "beta": ck.get("beta"), "lambda_hist": ck.get("lambda_hist"),
                            "d_ref_ms": ck.get("d_ref_ms"), "gamma": ck.get("gamma"), "state_dim": ck.get("state_dim"),
                            "has_policy": "policy" in ck, "has_optimizers": "optimizers" in ck, "has_state": "state" in ck,
                            "has_rng": "rng" in ck, "has_hist_sr": "hist_sr" in ck,
                            "has_replay": "replay" in ck, "has_ppo_buf": "ppo_buf" in ck,
                            "keys": sorted(list(ck.keys()))[:60]}
                    res["final_ckpt_torch_info"] = info
                    chk("final_ckpt_episode_7000", int(ck.get("episode", -1)) == 7000, str(ck.get("episode")))
                    chk("final_ckpt_algorithm_matches", ck.get("algorithm") == algo, f"{ck.get('algorithm')} vs {algo}")
                    exp_ok = (ck.get("experiment") == exp) or (ck.get("variant") == exp)
                    chk("final_ckpt_experiment_matches", exp_ok, f"{ck.get('experiment')}/{ck.get('variant')}")
                    chk("final_ckpt_reward_params_unchanged", all(abs(float(ck.get(k, -999)) - v) <= 1e-12 for k, v in [("alpha", 0.1), ("beta", 0.9), ("lambda_hist", 0.0), ("d_ref_ms", 400.0), ("gamma", 1.0)]), str({k: ck.get(k) for k in ["alpha", "beta", "lambda_hist", "d_ref_ms", "gamma"]}))
                    chk("final_ckpt_full_state_present", info["has_policy"] and info["has_optimizers"] and info["has_state"] and info["has_rng"] and info["has_hist_sr"] and (info["has_replay"] or info["has_ppo_buf"]), str({k: info[k] for k in ["has_policy", "has_optimizers", "has_state", "has_rng", "has_hist_sr", "has_replay", "has_ppo_buf"]}))
                except Exception as e:
                    chk("final_ckpt_torch_load", False, f"{type(e).__name__}: {e}")
        # pause_checkpoint for PPO not required but record if present
        if algo == "ppo":
            res["ppo_pause_checkpoint_ep5600_exists"] = (d / "checkpoints" / "pause_checkpoint_ep5600.pt").exists()
    except Exception as e:
        import traceback
        chk("verification_exception", False, f"{type(e).__name__}: {e}")
        res["traceback"] = traceback.format_exc()[-1500:]
    res["verified"] = all(res["checks"].values()) if res["checks"] else False
    return res


def verify_all_tasks(check_torch=True):
    out = []; missing = []
    for exp, algo in QUEUE:
        tid = ec.task_id(exp, algo)
        if not (ec.task_dir(exp, algo) / "DONE").exists():
            missing.append(tid); continue
        r = verify_task(tid, exp, algo, check_final_ckpt_torch=check_torch)
        out.append(r)
        if not r["verified"]: log(f"VERIFY_FAIL {tid}: {r['errors'][:3]}")
    summary = {"generated_at": ec.now_bjt(), "n_verified": sum(1 for r in out if r["verified"]), "n_tasks": 10,
               "all_verified": len(out) == 10 and all(r["verified"] for r in out),
               "pending_done_tasks": missing, "tasks": out}
    ec.atomic_json(ROOT / "diagnostics/ext7000_final_verification.json", summary)
    return summary


def stage3(algo, stages):
    tag = f"stage3_{algo}"
    if (stages.get(tag) or {}).get("commit"): return True
    pair = [(e, algo) for e in EXPS]
    if not all((ec.task_dir(e, a) / "DONE").exists() for e, a in pair): return False
    vres = []
    for e, a in pair:
        tid = ec.task_id(e, a)
        v = verify_task(tid, e, a, check_final_ckpt_torch=False)
        vres.append(v)
        if not v["verified"]:
            log(f"stage3 {algo}: verify failed {tid}: {v['errors'][:2]}")
            return False
    # build compressed artifacts + files
    files = ["reports", "data", "manifests"]
    rep_lines = [f"# EXT7000 阶段3完成报告：{algo.upper()}（K10-A / K11-A，Episode 5000→7000）", "",
                 f"- 生成时间：{ec.now_bjt()}；算法：{ec.DISPLAY[algo]}；两组任务：K10-A-7000_{algo}、K11-A-7000_{algo}",
                 "- 结论：两任务均从原始 Episode 5000 真实断点完整续训至 Episode 7000；合并历史 1..7000 连续且前 5000 行与原始历史逐字节一致；新增 5001..7000 共2000行；检查点已保存并通过 SHA256 核验。", "",
                 "## 任务核验", "",
                 "| 任务 | 合并历史行数 | 前5000行一致 | 新增行数 | 里程碑 5500/6000/6500/7000 | final last.pt Episode7000 | 最大Reward恒等误差 | 最大公式重算误差 |",
                 "|---|---|---|---|---|---|---|---|"]
    diag_tasks = []
    for v, (e, a) in zip(vres, pair):
        tid = ec.task_id(e, a); d = ec.task_dir(e, a)
        # gzip history and log
        hsrc = d / "history_1_7000.jsonl"; hdst = DATA / "history_gz" / f"{tid}_history_1_7000.jsonl.gz"
        hsha = gzip_file(hsrc, hdst)
        lsrc = LOGD / "logs" / f"EXT7000_{tid}.log"
        ldst = DATA / "training_logs" / f"{tid}.log.gz"
        lsha = None
        if lsrc.exists(): lsha = gzip_file(lsrc, ldst)
        # copy effective config/resume metadata
        edir = DATA / "effective_configs"; edir.mkdir(parents=True, exist_ok=True)
        ecfg_dst = edir / f"{tid}_effective_config.json"
        if (d / "effective_config.json").exists(): shutil.copy2(d / "effective_config.json", ecfg_dst)
        rsrc_dst = edir / f"{tid}_resume_source.json"
        if (d / "resume_source.json").exists(): shutil.copy2(d / "resume_source.json", rsrc_dst)
        # task manifest
        man_p = ROOT / "manifests" / f"EXT7000_{tid}_ARTIFACT_MANIFEST.json"
        man = _read_manifest(tid) or {}
        rc_info = v.get("reward_consistency", {})
        rep_lines.append(f"| {tid} | 7000 | {v['checks'].get('first_5000_lines_byte_exact_to_original')} | 2000 | all present | {v['checks'].get('final_ckpt_episode_7000', 'not_loaded_stage3')} / last==stage7000 {v['checks'].get('last_pt_equals_stage_7000')} | {rc_info.get('max_abs_reward_identity_field_err', 0):.3e} | {rc_info.get('max_abs_recomp_0.1S+0.9(1-L/400)_err', 0):.3e} |")
        diag_tasks.append({"task_id": tid, "experiment": e, "algorithm": a, "verified": v["verified"],
                           "checks": v["checks"], "first_5000_lines_sha256": v.get("first_5000_lines_sha256"),
                           "final_last_pt_sha256": v.get("final_last_pt_sha256"),
                           "final_last_pt_size": v.get("final_last_pt_size"),
                           "milestones": v.get("milestones"), "reward_consistency": rc_info,
                           "history_gz_path": str(hdst), "history_gz_sha256": hsha,
                           "log_gz_path": str(ldst) if lsha else None, "log_gz_sha256": lsha,
                           "effective_config_copy": str(ecfg_dst) if ecfg_dst.exists() else None,
                           "resume_source_copy": str(rsrc_dst) if rsrc_dst.exists() else None,
                           "task_artifact_manifest": str(man_p),
                           "checkpoint_sha256": {str(x.get("episode", x.get("name"))): x.get("sha256") for x in man.get("artifacts", [])},
                           "original_checkpoint_sha256": v.get("original_checkpoint_sha256"),
                           "original_history_sha256": v.get("original_history_sha256")})
    rep_lines += ["", "## 检查点路径与 SHA256（完整列表见对应任务 manifest）", "",
                  "| 任务 | 里程碑 | 路径 | SHA256 |", "|---|---|---|---|"]
    for v, (e, a) in zip(vres, pair):
        tid = ec.task_id(e, a); d = ec.task_dir(e, a)
        for x in v.get("milestones", []):
            rep_lines.append(f"| {tid} | {x['episode']} | {x['stage_path']} | {x['stage_sha256']} |")
        if v.get("final_last_pt_sha256"):
            rep_lines.append(f"| {tid} | last.pt | {d / 'last.pt'} | {v['final_last_pt_sha256']} |")
    rep_lines += ["", "## 压缩保存文件（仓库）", "",
                  "| 任务 | 合并7000历史压缩包 | SHA256 | 训练日志压缩包 | SHA256 |", "|---|---|---|---|---|"]
    for x in diag_tasks:
        rep_lines.append(f"| {x['task_id']} | {x['history_gz_path']} | {x['history_gz_sha256']} | {x['log_gz_path'] or 'N/A'} | {x['log_gz_sha256'] or 'N/A'} |")
    if algo == "ppo":
        rep_lines += ["", "- PPO 说明：两 PPO 任务在 Episode 5600 因用户要求保留 GPU0 空闲便于断点续训而被主动暂停并保存完整断点，之后从自身完整 `last.pt` 恢复续训；恢复次数=1；最终合并历史完整性通过核验（前5000行逐字节一致、5001–7000连续）。"]
    rep_lines += ["", "- 原始 Episode 5000 checkpoint/history 及原始控制实验目录保持未修改（SHA256 与恢复审计基线一致）。"]
    rep_p = ROOT / "reports" / f"EXT7000_STAGE3_{algo.upper()}_COMPLETION.md"; rep_p.parent.mkdir(exist_ok=True)
    rep_p.write_text("\n".join(rep_lines) + "\n", encoding="utf-8")
    ec.atomic_json(ROOT / "diagnostics" / f"ext7000_stage3_{algo}.json", {"generated_at": ec.now_bjt(), "algorithm": algo, "tasks": diag_tasks})
    commit_files = ["manifests", "data/history_gz", "data/training_logs", "data/effective_configs",
                    "reports/EXT7000_STAGE3_" + algo.upper() + "_COMPLETION.md", "diagnostics/ext7000_stage3_" + algo + ".json"]
    h = commit_stage(tag, f"EXT7000 stage3: {algo.upper()} K10-A/K11-A Episode-7000 completion verified; merged histories, logs, checkpoint SHA manifests", commit_files, stages)
    return bool(h)


def run_stage4(stages):
    if (stages.get("stage4") or {}).get("commit"): return True
    if not all((ec.task_dir(e, a) / "DONE").exists() for e, a in QUEUE):
        log("stage4 waiting: not all DONE"); return False
    log("stage4: verifying all 10 tasks artifacts/reward/checkpoints")
    v = verify_all_tasks(check_torch=True)
    if not v.get("all_verified"):
        log(f"stage4 verification failed: {v['n_verified']}/10; errors sample {[t['errors'][:2] for t in v['tasks'] if not t['verified']][:2]}")
        return False
    log("stage4: refreshing config identity audit")
    r = run([PY, "-I", str(HERE / "ext7000_config_audit.py")], cwd=ROOT, timeout=600)
    log(f"config_audit rc={r.returncode} tail={(r.stdout or '')[-200:]} err={(r.stderr or '')[-200:]}")
    if r.returncode != 0: return False
    ca = json.loads((ROOT / "diagnostics/ext7000_config_identity.json").read_text())
    if ca.get("pending_actual_extension_config") or not ca.get("all_identity_checks_pass_for_available"):
        log(f"stage4 config audit incomplete/failed: pending={ca.get('pending_actual_extension_config')} ok={ca.get('all_identity_checks_pass_for_available')}")
        return False
    log("stage4: running ext7000_analysis --require-full")
    r = run([PY, "-I", str(HERE / "ext7000_analysis.py"), "--require-full"], cwd=ROOT, timeout=900)
    log(f"analysis rc={r.returncode} tail={(r.stdout or '')[-300:]} err={(r.stderr or '')[-300:]}")
    if r.returncode != 0: return False
    log("stage4: verifying M100 Episode-5001 boundary and 7000 series")
    mcsv = ROOT / "plots/data/ext7000_m100_series.csv"
    with open(mcsv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_key = {}
    for rr in rows:
        by_key.setdefault((rr["experiment"], rr["algorithm"]), []).append(rr)
    bad = []
    for exp, algo in QUEUE:
        tid = ec.task_id(exp, algo); arr = by_key.get((exp, algo), [])
        if len(arr) != 7000: bad.append(f"{tid}: rows={len(arr)}"); continue
        if not (arr[0]["episode"] == "1" and arr[-1]["episode"] == "7000"): bad.append(f"{tid}: ep range")
        r5001 = [x for x in arr if x["episode"] == "5001"]
        if not r5001 or r5001[0]["window_start"] != "4902" or r5001[0]["window_end"] != "5001": bad.append(f"{tid}: ep5001 window")
        r5000 = [x for x in arr if x["episode"] == "5000"]
        if not r5000 or r5000[0]["window_start"] != "4901" or r5000[0]["window_end"] != "5000": bad.append(f"{tid}: ep5000 window")
    if bad:
        log(f"stage4 M100 boundary FAIL {bad[:8]}"); return False
    log("stage4: running ext7000_plots --require-full")
    r = run([PY, "-I", str(HERE / "ext7000_plots.py"), "--require-full"], cwd=ROOT, timeout=1200)
    log(f"plots rc={r.returncode} tail={(r.stdout or '')[-300:]} err={(r.stderr or '')[-300:]}")
    if r.returncode != 0: return False
    log("stage4: running ext7000_reports")
    r = run([PY, "-I", str(HERE / "ext7000_reports.py")], cwd=ROOT, timeout=900)
    log(f"reports rc={r.returncode} tail={(r.stdout or '')[-300:]} err={(r.stderr or '')[-300:]}")
    if r.returncode != 0: return False
    # verify required figures/files
    stems = ["fig1_ext7000_m100_grid", "fig2_ext7000_reward_m100_k10a_vs_k11a", "fig3_ext7000_m100_zoom_3500_7000",
             "fig4_ext7000_algo_vs_group_grid", "fig5_ext7000_window_comparison_bars",
             "fig6_ext7000_expert_action_heatmaps", "fig7_ext7000_mec_node_action_heatmaps"]
    miss = []
    for s in stems:
        for q in [f"plots/{s}.png", f"plots/{s}.pdf", f"plots/data/{s}_source.csv"]:
            if not (ROOT / q).exists(): miss.append(q)
    for q in ["EXT7000_TRAINING_STATS.csv", "EXT7000_WINDOW_COMPARISON.csv", "EXT7000_ACTION_CONCENTRATION.csv",
              "EXT7000_CONVERGENCE_ANALYSIS.md", "EXT7000_K10A_VS_K11A_REPORT.md", "EXT7000_FINAL_REPORT.md",
              "EXT7000_CONFIG_IDENTITY_AUDIT.md", "EXT7000_RESUME_AUDIT.md"]:
        if not (ROOT / q).exists(): miss.append(q)
    if miss:
        log(f"stage4 missing files {miss[:10]}"); return False
    files = ["EXT7000_TRAINING_STATS.csv", "EXT7000_WINDOW_COMPARISON.csv", "EXT7000_ACTION_CONCENTRATION.csv",
             "EXT7000_CONVERGENCE_ANALYSIS.md", "EXT7000_K10A_VS_K11A_REPORT.md",
             "EXT7000_CONFIG_IDENTITY_AUDIT.md", "diagnostics", "plots",
             "scripts/ext7000_analysis.py", "scripts/ext7000_plots.py", "scripts/ext7000_reports.py", "scripts/ext7000_finalize.py"]
    h = commit_stage("stage4", "EXT7000 stage4: all-10 completion verification, config/reward audit, full window statistics, action concentration, convergence + K10-A vs K11-A reports, 7 figures (PNG/PDF/source CSV)", files, stages, push_timeout=600)
    return bool(h)


def api_get(url, timeout=60):
    r = subprocess.run(["curl", "-sS", "--max-time", str(timeout), "-H", "Accept: application/vnd.github+json", url],
                       capture_output=True, text=True, timeout=timeout + 10)
    if r.returncode != 0: raise RuntimeError(f"curl failed {r.returncode}: {r.stderr[-200:]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def local_blob_sha(path):
    rc, out, err = git_out(["hash-object", str(path)], timeout=30)
    if rc != 0: raise RuntimeError(err)
    return out


def verify_remote(commit, required_files, timeout_sec=300):
    t0 = time.time(); last_err = []
    while time.time() - t0 < timeout_sec:
        errors = []; remote_head = None
        try:
            rc, ls, _ = git_out(["ls-remote", "origin", f"refs/heads/{BRANCH}"], timeout=60)
            if rc == 0 and ls.strip(): remote_head = ls.split()[0]
        except Exception as e: errors.append(f"ls-remote: {e}")
        if remote_head != commit: errors.append(f"remote_head {remote_head} != {commit}")
        tree = None
        try:
            cur = commit
            for part in REL.split("/"):
                obj = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}", timeout=60)
                m = [x for x in obj.get("tree", []) if x.get("path") == part and x.get("type") == "tree"]
                if not m: raise RuntimeError("EXT7000 path not found in remote tree")
                cur = m[0]["sha"]
            tr = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}?recursive=1", timeout=60)
            entries = {f"{REL}/{x['path']}": x for x in tr.get("tree", []) if x.get("type") == "blob"}
            tree = {"truncated": tr.get("truncated"), "entries": entries}
        except Exception as e:
            errors.append(f"tree: {e}")
        files_checked = 0; missing = []; mismatch = []
        manifest_rel = f"{REL}/EXT7000_COMPLETION_MANIFEST.json"
        if tree and not tree.get("truncated"):
            for rel in required_files:
                full = REPO / rel
                if not full.exists(): missing.append(rel); continue
                if rel.endswith("EXT7000_COMPLETION_MANIFEST.json"): continue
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
            res = {"verified_at": ec.now_bjt(), "commit": commit, "remote_head": remote_head, "branch": BRANCH,
                   "remote_matches_commit": True, "verified_files": files_checked, "required_files_count": len(required_files),
                   "required_files_missing": [], "required_files_missing_count": 0, "sha_mismatch": [],
                   "manifest_api_hash_match": manifest_ok, "errors": [], "remote_verified": True}
            log(f"verify commit={commit[:12]} ok=True files={files_checked}"); return res
        last_err = errors
        log(f"verify retry commit={commit[:12]} errors={errors[:2]} missing={len(missing)} mismatch={len(mismatch)}")
        time.sleep(15)
    return {"verified_at": ec.now_bjt(), "commit": commit, "remote_head": None, "branch": BRANCH,
            "remote_matches_commit": False, "verified_files": 0, "required_files_missing": [], "required_files_missing_count": None,
            "sha_mismatch": [], "manifest_api_hash_match": False, "errors": last_err, "remote_verified": False}


def snapshot_status(tag="final"):
    dst = ROOT / "final_status"; dst.mkdir(parents=True, exist_ok=True)
    mapping = {"STATUS.md": "STATUS_final.md", "progress.json": "progress_final.json", "latest_eta.json": "latest_eta_final.json",
               "watchdog_status.json": "watchdog_status_final.json", "git_push_status.json": "git_push_status_final.json",
               "ext7000_git_status.json": "ext7000_git_status_final.json", "ext7000_ops_state.json": "ext7000_ops_state_final.json",
               "recovery.log": "recovery_final.log.txt", "finalize.log": "finalize_final.log.txt"}
    for srcn, dstn in mapping.items():
        p = LOGD / srcn
        if p.exists():
            try: shutil.copy2(p, dst / dstn)
            except Exception: pass
    for srcn, dstn in [("EXT7000_PROGRESS_LOG.md", "EXT7000_PROGRESS_LOG.md"), ("EXT7000_RECOVERY_LOG.md", "EXT7000_RECOVERY_LOG.md")]:
        p = ROOT / srcn
        if p.exists():
            try: shutil.copy2(p, dst / dstn)
            except Exception: pass
    reps = sorted((LOGD / "reports").glob("EXT7000_PROGRESS_REPORT_*.md"))
    if reps:
        try: shutil.copy2(reps[-1], dst / "EXT7000_LATEST_PROGRESS_REPORT.md")
        except Exception: pass
    if (LOGD / "logs").exists():
        ld = dst / "training_logs_plain"; ld.mkdir(exist_ok=True)
        for p in sorted((LOGD / "logs").glob("*")):
            if p.is_file():
                try: shutil.copy2(p, ld / p.name)
                except Exception: pass
    return dst


def collect_rel_files():
    """All git-tracked/untracked files under experiment dir except ignored and tmp, with SHA256."""
    files = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file(): continue
        rel = str(p.relative_to(ROOT))
        if "__pycache__" in rel or rel.endswith(".pyc") or rel.endswith(".tmp") or ".tmp." in rel: continue
        ig = run(["git", "check-ignore", "-q", f"{REL}/{rel}"], cwd=REPO, timeout=20)
        if ig.returncode == 0: continue
        files.append((rel, ec.sha256_file(p), p.stat().st_size))
    return files


def make_completion_manifest(verification, stages):
    tasks_info = []
    for exp, algo in QUEUE:
        tid = ec.task_id(exp, algo); d = ec.task_dir(exp, algo)
        man = _read_manifest(tid) or {}
        v = {x["task_id"]: x for x in verification.get("tasks", [])}.get(tid, {})
        tstate = {}
        try: tstate = json.loads((LOGD / "ext7000_ops_state.json").read_text()).get("tasks", {}).get(tid, {})
        except Exception: pass
        ts = {}
        try: ts = json.loads((d / "training_summary.json").read_text())
        except Exception: pass
        tasks_info.append({"task_id": tid, "experiment": exp, "variant": ec.EXP_SHORT[exp], "algorithm": algo,
                           "completed": bool((d / "DONE").exists()), "verified": v.get("verified"),
                           "history_1_7000_path": str(d / "history_1_7000.jsonl"),
                           "history_5001_7000_path": str(d / "history_5001_7000.jsonl"),
                           "history_rows": 7000, "new_episodes": 2000,
                           "first_5000_lines_byte_exact": v.get("checks", {}).get("first_5000_lines_byte_exact_to_original"),
                           "first_5000_lines_sha256": v.get("first_5000_lines_sha256"),
                           "original_checkpoint_path": str(ec.original_checkpoint(exp, algo)),
                           "original_checkpoint_sha256": v.get("original_checkpoint_sha256"),
                           "original_history_sha256": v.get("original_history_sha256"),
                           "final_last_pt_path": str(d / "last.pt"), "final_last_pt_sha256": v.get("final_last_pt_sha256"),
                           "final_last_pt_size": v.get("final_last_pt_size"),
                           "milestones": v.get("milestones"),
                           "checkpoint_sha256": {str(x.get("episode", x.get("name"))): {"path": x.get("path"), "sha256": x.get("sha256"), "size_bytes": x.get("size_bytes")} for x in man.get("artifacts", [])},
                           "reward_consistency": v.get("reward_consistency"),
                           "training_summary": ts, "ops_state": {k: tstate.get(k) for k in ["status", "resume_mode", "attempts", "recovered_count", "started_epoch", "completed_at", "last_episode", "new_done"]},
                           "compressed_history_repo": f"data/history_gz/{tid}_history_1_7000.jsonl.gz",
                           "task_artifact_manifest_repo": f"manifests/EXT7000_{tid}_ARTIFACT_MANIFEST.json"})
    relfiles = collect_rel_files()
    req = {}
    for rel, sha, sz in relfiles:
        if rel == "EXT7000_COMPLETION_MANIFEST.json": continue
        req[rel] = {"sha256": sha, "size_bytes": sz}
    man = {
        "schema": "ext7000_completion_manifest_v1",
        "generated_at": ec.now_bjt(),
        "experiment": "K10-A / K11-A Episode 5000->7000 extended training",
        "status": "completed_awaiting_final_github_verification",
        "scope": {"original_episode": 5000, "target_episode": 7000, "new_episodes_per_task": 2000,
                  "tasks": 10, "total_new_episodes": 20000, "closed_loop_validation": False,
                  "other_experiment_groups": False, "reward": "K10-A unchanged: R=0.1*S+0.9*(1-L/400); lambda_hist=0; d_ref=400ms; gamma=1"},
        "execution": {"ops_started_at": None, "last_task_completed_at": None, "wall_clock_elapsed": None,
                      "gpu_policy": "GPU0 reserved free per user request; own tasks GPU1/GPU2 only; max 2 own processes per GPU; other users untouched",
                      "ppo_recovery_note": "PPO pair paused at full Episode-5600 checkpoints due user request to keep one GPU free, resumed from own complete last.pt; no training state lost"},
        "verification": {"all_verified": verification.get("all_verified"), "n_verified": verification.get("n_verified"),
                         "n_tasks": 10, "script": "scripts/ext7000_finalize.py::verify_task / diagnostics/ext7000_final_verification.json",
                         "resume_audit": "EXT7000_RESUME_AUDIT.md", "config_identity_audit": "EXT7000_CONFIG_IDENTITY_AUDIT.md",
                         "m100_definition": "W_e=[max(1,e-99),e]; Reward_M100=mean reward; SR_M100=mean success; Latency_M100=sum_{success in W_e} L_i / count_success (NaN if none); Episode 5001 uses 4902..5001",
                         "selected_checks": {k: v.get("checks") for k, v in [(x["task_id"], x) for x in verification.get("tasks", [])]}},
        "tasks": tasks_info,
        "required_deliverables": ["EXT7000_RESUME_AUDIT.md", "EXT7000_CONFIG_IDENTITY_AUDIT.md", "EXT7000_TRAINING_STATS.csv",
                                  "EXT7000_WINDOW_COMPARISON.csv", "EXT7000_ACTION_CONCENTRATION.csv", "EXT7000_CONVERGENCE_ANALYSIS.md",
                                  "EXT7000_K10A_VS_K11A_REPORT.md", "EXT7000_FINAL_REPORT.md", "EXT7000_COMPLETION_MANIFEST.json"],
        "figures": [f"plots/{s}_source.csv" for s in []] + [
            {"stem": s, "png": f"plots/{s}.png", "pdf": f"plots/{s}.pdf", "source_csv": f"plots/data/{s}_source.csv"}
            for s in ["fig1_ext7000_m100_grid", "fig2_ext7000_reward_m100_k10a_vs_k11a", "fig3_ext7000_m100_zoom_3500_7000",
                      "fig4_ext7000_algo_vs_group_grid", "fig5_ext7000_window_comparison_bars",
                      "fig6_ext7000_expert_action_heatmaps", "fig7_ext7000_mec_node_action_heatmaps"]],
        "required_files_sha256_excluding_manifest": req,
        "required_files_count_excluding_manifest": len(req),
        "stages": {k: (v.get("commit") if isinstance(v, dict) else v) for k, v in stages.items()},
        "large_artifacts_note": "Full training checkpoints (*.pt) and replay buffers remain on server /data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000; only paths and SHA256 are recorded here/repo. Compressed merged 7000 histories and compressed training logs are in repo data/.",
        "github": None
    }
    # execution timing from ops state
    try:
        ops = json.loads((LOGD / "ext7000_ops_state.json").read_text())
        started = ops.get("started_at")
        comps = [t.get("completed_at") for t in ops.get("tasks", {}).values() if t.get("completed_at")]
        lastc = max(comps) if comps else ec.now_bjt()
        man["execution"]["ops_started_at"] = started; man["execution"]["last_task_completed_at"] = lastc
        try:
            t0 = datetime.strptime(started, "%Y-%m-%d %H:%M:%S"); t1 = datetime.strptime(lastc, "%Y-%m-%d %H:%M:%S")
            sec = int((t1 - t0).total_seconds()); man["execution"]["wall_clock_elapsed"] = f"{sec//3600:02d}:{(sec%3600)//60:02d}:{sec%60:02d}"
        except Exception: pass
    except Exception: pass
    return man


def stop_own_services():
    try:
        r = subprocess.run(["pgrep", "-af", "ext7000_k10_base_train.py|ext7000_k10_ext_train.py|ext7000_k11a_sac_ext_train.py|train_p9k11.py|k11a_extension/scripts/ext_train.py"], capture_output=True, text=True, timeout=10)
        own_live = []
        for ln in r.stdout.splitlines():
            if "k10a_k11a_extended_training_7000" in ln or "ext7000_" in ln: own_live.append(ln)
        if own_live:
            log("not stopping services: own training still running: " + own_live[0][:180]); return False
    except Exception: pass
    try: (LOGD / "STOP_SERVICES").write_text(ec.now_bjt() + "\n")
    except Exception: pass
    try: (LOGD / "STOP_PUSH_DAEMON").write_text(ec.now_bjt() + "\n")
    except Exception: pass
    stopped = []
    for pat in ["scripts/ext7000_ops.py", "scripts/ext7000_watchdog.py", "scripts/ext7000_push_daemon.py"]:
        try:
            out = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True, timeout=10).stdout.split()
            for pid in out:
                try:
                    if int(pid) != os.getpid(): os.kill(int(pid), signal.SIGTERM); stopped.append(pid)
                except Exception: pass
        except Exception: pass
    log(f"STOP_OWN_SERVICES signaled pids={stopped}")
    return True


def run_final_pipeline(stages):
    if not run_stage4(stages): return False
    if (stages.get("stage5") or {}).get("commit") is None:
        snap = snapshot_status()
        ver = json.loads((ROOT / "diagnostics/ext7000_final_verification.json").read_text())
        man = make_completion_manifest(ver, stages)
        ec.atomic_json(ROOT / "EXT7000_COMPLETION_MANIFEST.json", man)
        files = ["EXT7000_FINAL_REPORT.md", "EXT7000_COMPLETION_MANIFEST.json", "final_status",
                 "EXT7000_PROGRESS_LOG.md", "EXT7000_RECOVERY_LOG.md", "configs", "scripts/ext7000_common.py",
                 "scripts/ext7000_audit.py", "scripts/ext7000_verify_resume.py", "scripts/ext7000_smoke_test.py",
                 "scripts/ext7000_config_audit.py", "scripts/ext7000_ops.py", "scripts/ext7000_watchdog.py",
                 "scripts/ext7000_push_daemon.py", "diagnostics/ext7000_resume_audit.json", "diagnostics/ext7000_resume_verify.json",
                 "diagnostics/ext7000_smoke_test.json", "diagnostics/ext7000_trainer_patch.diff", "EXT7000_RESUME_AUDIT.md"]
        h5 = commit_stage("stage5", "EXT7000 stage5: final Chinese report (13 questions), completion manifest, final status snapshot and full artifact inventory", files, stages, push_timeout=600)
        if not h5: raise RuntimeError("stage5 commit failed")
    h5 = stages["stage5"]["commit"]
    if not push_and_wait(h5, timeout_sec=600): log("stage5 push not confirmed; verify will retry")
    rc, out, _ = git_out(["ls-tree", "-r", "--name-only", h5, REL], timeout=240)
    req = [x.strip() for x in out.splitlines() if x.strip()]
    verA = verify_remote(h5, req, timeout_sec=600)
    ec.atomic_json(LOGD / "ext7000_remote_verify_A.json", verA)
    if not verA.get("remote_verified"):
        raise RuntimeError(f"remote verify A failed: {verA.get('errors')}")
    links = {"repo": f"https://github.com/{REPO_SLUG}", "branch": f"https://github.com/{REPO_SLUG}/tree/{BRANCH}",
             "final_report": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/EXT7000_FINAL_REPORT.md",
             "manifest": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/EXT7000_COMPLETION_MANIFEST.json",
             "resume_audit": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/EXT7000_RESUME_AUDIT.md",
             "config_identity_audit": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/EXT7000_CONFIG_IDENTITY_AUDIT.md",
             "training_stats_csv": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/EXT7000_TRAINING_STATS.csv",
             "window_comparison_csv": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/EXT7000_WINDOW_COMPARISON.csv",
             "action_concentration_csv": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/EXT7000_ACTION_CONCENTRATION.csv",
             "convergence_report": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/EXT7000_CONVERGENCE_ANALYSIS.md",
             "k10a_vs_k11a_report": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/EXT7000_K10A_VS_K11A_REPORT.md",
             "figures_dir": f"https://github.com/{REPO_SLUG}/tree/{h5}/{REL}/plots",
             "figures": {f"fig{i}": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/plots/{s}.png" for i, s in enumerate(
                 ["fig1_ext7000_m100_grid", "fig2_ext7000_reward_m100_k10a_vs_k11a", "fig3_ext7000_m100_zoom_3500_7000",
                  "fig4_ext7000_algo_vs_group_grid", "fig5_ext7000_window_comparison_bars",
                  "fig6_ext7000_expert_action_heatmaps", "fig7_ext7000_mec_node_action_heatmaps"], 1)},
             "progress_log": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/EXT7000_PROGRESS_LOG.md"}
    man_p = ROOT / "EXT7000_COMPLETION_MANIFEST.json"; fr_p = ROOT / "EXT7000_FINAL_REPORT.md"
    man = json.loads(man_p.read_text()); man["github"] = {"result_commit": h5, "branch": BRANCH, "remote_verified": True,
                                                           "links": links, "remote_verification_A": verA,
                                                           "metadata_generated_at": ec.now_bjt()}
    man["status"] = "completed_verified_result_commit"
    ec.atomic_json(man_p, man)
    txt = fr_p.read_text()
    if "## 九、GitHub 最终发布与远端核验" not in txt:
        txt += "\n## 九、GitHub 最终发布与远端核验\n" + f"- 结果提交（stage5）：`{h5}`；分支 `{BRANCH}`；GitHub 远端树/文件 SHA 校验通过（verified_files={verA.get('verified_files')}，missing=0，mismatch=0，manifest_api_hash_match=True）。\n- 链接：" + "; ".join(f"{k}: {v}" for k, v in links.items() if k != "figures") + "; figures=" + str(links["figures"]) + "\n- 说明：本报告与完成清单在最终元数据提交后仍保留同一结果提交内容；最终元数据提交记录见 `EXT7000_FINAL_STATUS.json` 与服务器 `final_publish_info.json`。\n"
        fr_p.write_text(txt, encoding="utf-8")
    # update manifest required_files sha for changed final report + manifest? manifest excludes itself; update final report sha.
    try:
        man = json.loads(man_p.read_text())
        reqd = man.get("required_files_sha256_excluding_manifest", {})
        if "EXT7000_FINAL_REPORT.md" in reqd:
            reqd["EXT7000_FINAL_REPORT.md"] = {"sha256": ec.sha256_file(fr_p), "size_bytes": fr_p.stat().st_size}
        ec.atomic_json(man_p, man)
    except Exception: pass
    status_obj = {"generated_at": ec.now_bjt(), "status": "completed_verified", "experiment": "EXT7000 K10-A/K11-A 5000->7000",
                  "result_commit": h5, "branch": BRANCH, "remote_verified": True, "verified_files": verA.get("verified_files"),
                  "required_files_missing_count": 0, "sha_mismatch_count": 0, "manifest_api_hash_match": True,
                  "links": links, "deliverables": ["EXT7000_RESUME_AUDIT.md", "EXT7000_CONFIG_IDENTITY_AUDIT.md",
                     "EXT7000_TRAINING_STATS.csv", "EXT7000_WINDOW_COMPARISON.csv", "EXT7000_ACTION_CONCENTRATION.csv",
                     "EXT7000_CONVERGENCE_ANALYSIS.md", "EXT7000_K10A_VS_K11A_REPORT.md", "EXT7000_FINAL_REPORT.md",
                     "EXT7000_COMPLETION_MANIFEST.json"],
                  "note": "The metadata commit containing this file is the final pushed HEAD; its SHA is recorded in server final_publish_info.json and final response. Result commit is the stage5 commit containing reports/figures/data."}
    ec.atomic_json(ROOT / "EXT7000_FINAL_STATUS.json", status_obj)
    # metadata commit
    rc, st, _ = git_out(["diff", "--cached", "--name-only"])
    if any(x.strip() for x in st.splitlines()):
        pre = [x.strip() for x in st.splitlines() if x.strip()]
        log(f"metadata cleaning pre-existing staged {pre[:3]}"); run(["git", "reset", "--"] + pre, cwd=REPO, timeout=120)
    run(["git", "add", "-f", "--", f"{REL}/EXT7000_FINAL_REPORT.md", f"{REL}/EXT7000_COMPLETION_MANIFEST.json", f"{REL}/EXT7000_FINAL_STATUS.json"], cwd=REPO, timeout=180)
    c = run(["git", "commit", "-m", "EXT7000 final verification metadata: record result commit hash, GitHub links and remote verification\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], cwd=REPO, timeout=300)
    if c.returncode != 0: raise RuntimeError(f"metadata commit failed: {c.stderr[-300:]}")
    rc, hB, _ = git_out(["rev-parse", "HEAD"]); log(f"metadata COMMITTED {hB}")
    if not push_and_wait(hB, timeout_sec=600): log("metadata push not yet confirmed; verify will retry")
    rc, outB, _ = git_out(["ls-tree", "-r", "--name-only", hB, REL], timeout=240)
    reqB = [x.strip() for x in outB.splitlines() if x.strip()]
    verB = verify_remote(hB, reqB, timeout_sec=600)
    verB["result_commit"] = h5; verB["metadata_commit"] = hB; verB["links"] = links
    ec.atomic_json(LOGD / "ext7000_remote_verify.json", verB)
    if not verB.get("remote_verified"): raise RuntimeError(f"metadata remote verify failed: {verB.get('errors')}")
    pub = {"result_commit": h5, "metadata_commit": hB, "final_head": hB, "github_links": links, "remote_verification": verB,
           "completed_at": ec.now_bjt()}
    ec.atomic_json(LOGD / "final_publish_info.json", pub)
    # also update final_status snapshot with publish info? metadata commit already done; server snapshot only
    try:
        shutil.copy2(LOGD / "final_publish_info.json", ROOT / "final_status" / "final_publish_info.json")
        shutil.copy2(LOGD / "ext7000_remote_verify.json", ROOT / "final_status" / "ext7000_remote_verify.json")
    except Exception: pass
    (LOGD / "FINAL_EXT7000_PUBLISHED").write_text(f"{ec.now_bjt()} result_commit={h5} metadata_commit={hB} remote_head={verB['remote_head']}\n")
    stages["metadata"] = {"commit": hB, "time": ec.now_bjt(), "tag": "metadata"}; save_stages(stages)
    log(f"FINAL_PUBLISHED result={h5} metadata={hB} verified_files={verB.get('verified_files')}")
    snapshot_status()
    stop_own_services()
    return True


def all_done():
    return all((ec.task_dir(e, a) / "DONE").exists() for e, a in QUEUE)


def auto_once():
    stages = init_stages()
    for algo in ALGOS:
        if not (stages.get(f"stage3_{algo}") or {}).get("commit"):
            try: stage3(algo, stages)
            except Exception as e: log(f"stage3 {algo} error {type(e).__name__}: {e}")
    save_stages(stages)
    if all_done() and all((stages.get(f"stage3_{a}") or {}).get("commit") for a in ALGOS):
        if not (stages.get("stage4") or {}).get("commit"):
            try:
                if not run_stage4(stages): save_stages(stages); return False
            except Exception as e:
                log(f"stage4 error {type(e).__name__}: {e}"); save_stages(stages); return False
            save_stages(stages)
        if (stages.get("stage4") or {}).get("commit") and not (stages.get("stage5") or {}).get("commit"):
            try:
                if not run_final_pipeline(stages): save_stages(stages); return False
            except Exception as e:
                log(f"final pipeline error {type(e).__name__}: {e}"); save_stages(stages); return False
    save_stages(stages)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--stage", choices=["auto", "stage3", "stage4", "final"], default="auto")
    ap.add_argument("--algorithm", choices=ALGOS, default="")
    args = ap.parse_args()
    LOGD.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK_P, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another ext7000_finalize holds lock", flush=True); return 3
    while True:
        if FIN_MARK.exists():
            log("FINAL_EXT7000_PUBLISHED exists; finalize exiting"); return 0
        if args.stage == "stage3" and args.algorithm:
            stages = init_stages(); stage3(args.algorithm, stages); save_stages(stages)
            if not args.loop: break
        elif args.stage == "stage4":
            stages = init_stages(); run_stage4(stages); save_stages(stages)
            if not args.loop: break
        elif args.stage == "final":
            stages = init_stages()
            try:
                ok = run_final_pipeline(stages); print("final ok", ok); return 0 if ok else 1
            except Exception as e:
                log(f"final pipeline error {type(e).__name__}: {e}"); return 1
        else:
            try: auto_once()
            except Exception as e:
                log(f"auto_once error {type(e).__name__}: {e}")
            if not args.loop: break
        if not args.loop: break
        time.sleep(20)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
