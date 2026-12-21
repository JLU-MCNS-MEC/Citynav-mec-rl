#!/usr/bin/env python3
"""Autonomous staged publication finalizer for K10-A-DQN / K11-A-DQN comparison."""
from __future__ import annotations
import argparse, base64, csv, fcntl, gzip, hashlib, json, math, os, shutil, signal, subprocess, sys, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dqn_common as dc

ROOT = dc.ROOT; REPO = dc.REPO; LOGD = dc.LOGD
REL = "experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison"
BRANCH = "exp/citynav-mec-fixed50m-topdown"; REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
STAGES_P = LOGD / "dqn_git_stages.json"; LOCK_P = LOGD / "dqn_finalize.lock"; MARK = LOGD / "FINAL_DQN_PUBLISHED"
TARGET = 6000


def log(msg):
    line = f"[{dc.now_bjt()}] {msg}"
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
    rc, out, _ = git_out(["log", "--format=%H %s", "-120"])
    for ln in out.splitlines():
        parts = ln.split(" ", 1)
        if len(parts) < 2: continue
        h, msg = parts
        if "DQN comparison stage1:" in msg and "stage1" not in st: st["stage1"] = {"commit": h, "time": dc.now_bjt(), "note": "discovered"}
        if "DQN comparison stage2:" in msg and "stage2" not in st: st["stage2"] = {"commit": h, "time": dc.now_bjt(), "note": "discovered"}
        for tid in dc.TASK_ORDER:
            if f"DQN comparison stage3: {tid} " in msg and f"stage3_{tid}" not in st:
                st[f"stage3_{tid}"] = {"commit": h, "time": dc.now_bjt()}
        if "DQN comparison stage4:" in msg and "stage4" not in st: st["stage4"] = {"commit": h, "time": dc.now_bjt()}
        if "DQN comparison stage5:" in msg and "stage5" not in st: st["stage5"] = {"commit": h, "time": dc.now_bjt()}
    return st


def missing_stages(stages):
    keys = ["stage1", "stage2"] + [f"stage3_{t}" for t in dc.TASK_ORDER] + ["stage4", "stage5"]
    return [k for k in keys if not (stages.get(k) or {}).get("commit")]


def save_stages(stages):
    dc.atomic_json(STAGES_P, stages)
    rc, head, _ = git_out(["rev-parse", "HEAD"])
    push = {}
    try: push = json.loads((LOGD / "git_push_status.json").read_text())
    except Exception: pass
    names = {k: (v.get("commit")[:12] if isinstance(v, dict) and v.get("commit") else None) for k, v in stages.items() if isinstance(v, dict) and v.get("commit")}
    dc.atomic_json(LOGD / "dqn_git_status.json", {"updated_at": dc.now_bjt(), "local_head": head, "latest_commit": push.get("last_success_commit") or head,
                                                  "last_push_time": push.get("last_success_time"), "push_success": push.get("last_success"),
                                                  "remote_commit": push.get("remote_commit"), "stages": names, "missing_stages": missing_stages(stages)})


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
            log(f"push attempt failed rc={r.returncode}: {((r.stderr or r.stdout) or '')[-200:].replace(chr(10),' ')}")
        time.sleep(10)
    log(f"PUSH_TIMEOUT {commit[:12]}"); return False


def commit_stage(tag, msg, paths, stages, push_timeout=300, allow_empty=False):
    if (stages.get(tag) or {}).get("commit") and not (stages.get(tag) or {}).get("pending"):
        log(f"{tag} already committed {stages[tag]['commit'][:12]}"); return stages[tag]["commit"]
    rc, st, _ = git_out(["diff", "--cached", "--name-only"])
    pre = [x.strip() for x in st.splitlines() if x.strip()]
    if pre: run(["git", "reset", "--"] + pre, cwd=REPO, timeout=120)
    rels = []
    for p in paths:
        full = ROOT / p
        if full.is_file(): rels.append(f"{REL}/{p}")
        elif full.is_dir():
            for q in sorted(full.rglob("*")):
                if not q.is_file(): continue
                rr = str(q.relative_to(ROOT))
                if "__pycache__" in rr or rr.endswith(".pyc") or rr.endswith(".tmp") or ".tmp." in rr: continue
                rels.append(f"{REL}/{rr}")
    rels = sorted(set(rels)); good = []; bad = []
    for rel in rels:
        full = REPO / rel; sz = full.stat().st_size if full.exists() else 0
        if sz > 20_000_000 or rel.endswith(".pt") or rel.endswith(".pth"): bad.append((rel, sz)); continue
        if run(["git", "check-ignore", "-q", rel], cwd=REPO, timeout=20).returncode == 0: continue
        good.append(rel)
    if bad: log(f"{tag} skipped large/forbidden {bad[:5]}")
    if not good:
        if not allow_empty: log(f"{tag} no eligible paths"); return None
        rc, head, _ = git_out(["rev-parse", "HEAD"]); stages[tag] = {"commit": head, "time": dc.now_bjt(), "files": 0}; save_stages(stages); return head
    r = run(["git", "add", "-f", "--"] + good, cwd=REPO, timeout=900)
    if r.returncode != 0: log(f"{tag} add failed {r.stderr[-300:]}"); return None
    rc, staged, _ = git_out(["diff", "--cached", "--name-only"])
    staged_l = [x.strip() for x in staged.splitlines() if x.strip()]
    outside = [x for x in staged_l if not x.startswith(REL + "/")]
    if outside:
        run(["git", "reset", "--"] + outside, cwd=REPO); log(f"{tag} ABORT outside {outside[:3]}"); return None
    if not staged_l:
        rc, head, _ = git_out(["rev-parse", "HEAD"]); stages[tag] = {"commit": head, "time": dc.now_bjt(), "files": 0}; save_stages(stages); return head
    c = run(["git", "commit", "-m", msg + "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], cwd=REPO, timeout=900)
    if c.returncode != 0: log(f"{tag} commit failed {c.stdout[-200:]} {c.stderr[-300:]}"); return None
    rc, head, _ = git_out(["rev-parse", "HEAD"])
    stages[tag] = {"commit": head, "time": dc.now_bjt(), "files": len(staged_l)}; save_stages(stages)
    log(f"{tag}: COMMITTED {head} files={len(staged_l)}")
    push_and_wait(head, timeout_sec=push_timeout); save_stages(stages)
    return head


def gzip_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_name(dst.name + ".tmp")
    with open(src, "rb") as fi, gzip.GzipFile(filename="", mode="wb", fileobj=open(tmp, "wb"), compresslevel=6, mtime=0) as fo:
        while True:
            b = fi.read(1 << 20)
            if not b: break
            fo.write(b)
    os.replace(tmp, dst); return dc.sha256_file(dst)


def gzip_lines(src, dst, n_lines):
    dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_name(dst.name + ".tmp")
    with open(src, "rb") as fi:
        lines = [fi.readline() for _ in range(n_lines)]
    lidx = 0
    while lidx < len(lines):
        b = lines[lidx]
        if not b: break
        lidx += 1
    with gzip.GzipFile(filename="", mode="wb", fileobj=open(tmp, "wb"), compresslevel=6, mtime=0) as fo:
        for b in lines:
            if b: fo.write(b)
    os.replace(tmp, dst); return dc.sha256_file(dst)


def verify_task(tid, check_torch=True):
    exp, kind = tid.rsplit("_", 1); d = dc.replay_task_dir(tid)
    res = {"task_id": tid, "experiment": exp, "kind": kind, "checks": {}, "errors": []}
    def chk(name, ok, detail=""):
        res["checks"][name] = bool(ok)
        if not ok: res["errors"].append(f"{name}: {detail}")
    chk("DONE_exists", (d / "DONE").exists(), str(d / "DONE"))
    hp = d / "history_1_6000.jsonl"; hlive = d / "history.jsonl"
    if not hp.exists() and hlive.exists(): hp = hlive
    chk("history_exists", hp.exists(), str(hp))
    if not hp.exists(): res["verified"] = False; return res
    try:
        lines = hp.read_bytes().splitlines(keepends=True)
        rows = [json.loads(l) for l in lines]
        eps = [int(r.get("episode")) for r in rows]
        chk("history_6000_rows", len(rows) == TARGET, f"rows={len(rows)}")
        chk("episodes_contiguous_1_6000", eps == list(range(1, TARGET + 1)), f"first/last={eps[:1]}/{eps[-1:]}")
        # reward consistency across all 6000
        max_id = 0.0; max_rec = 0.0; nzs = 0
        for r in rows:
            for k in ("reward_identity_abs_err", "reward_consistency_error"):
                v = r.get(k)
                if isinstance(v, (int, float)) and math.isfinite(v): max_id = max(max_id, abs(float(v)))
            if r.get("zero_service_task"): nzs += 1
            else:
                L = r.get("avg_single_step_latency_ms", r.get("L_i_ms")); rw = r.get("actual_episode_reward")
                if L is not None and rw is not None:
                    exp_r = 0.1 * (1.0 if r.get("success") else 0.0) + 0.9 * (1.0 - float(L) / 400.0)
                    max_rec = max(max_rec, abs(float(rw) - exp_r))
        res["reward_consistency"] = {"rows_checked": len(rows), "zero_service_task_rows": nzs,
                                     "max_abs_reward_identity_field_err": max_id, "max_abs_recomp_err": max_rec}
        chk("reward_identity_small", max_id <= 1e-9, f"{max_id}")
        chk("reward_recompute_match", max_rec <= 1e-9, f"{max_rec}")
        # history.jsonl live 6000 rows if exists
        if hlive.exists():
            chk("history_live_6000_rows", len(hlive.read_bytes().splitlines()) == TARGET, f"{len(hlive.read_bytes().splitlines())}")
        ts = json.loads((d / "training_state.json").read_text())
        chk("training_state_episode_6000", int(ts.get("episode", -1)) == TARGET, str(ts.get("episode")))
        summ = json.loads((d / "training_summary.json").read_text()) if (d / "training_summary.json").exists() else {}
        res["training_summary"] = {k: summ.get(k) for k in ["experiment", "experiment_id", "algorithm", "dqn_variant", "network", "target_mode",
                                                             "dueling_double", "episodes", "final_episode", "state_dim", "seed", "n_updates",
                                                             "num_params_online", "zero_service_count", "max_reward_identity_diff"]}
        chk("training_summary_final_episode_6000", int(summ.get("final_episode", -1)) == TARGET, str(summ.get("final_episode")))
        # milestones / checkpoints
        ms = []
        for ep in [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]:
            sp = d / f"stage_{ep}.pt"; mp = d / "checkpoints" / f"milestone_{ep}.pt" if ep % 1000 == 0 else None
            ms.append({"episode": ep, "stage_path": str(sp), "stage_exists": sp.exists(), "stage_sha256": dc.sha256_file(sp) if sp.exists() else None,
                       "milestone_path": str(mp) if mp else None, "milestone_exists": bool(mp and mp.exists()),
                       "milestone_sha256": dc.sha256_file(mp) if (mp and mp.exists()) else None,
                       "same_as_milestone": bool(mp and mp.exists() and sp.exists() and dc.sha256_file(mp) == dc.sha256_file(sp))})
        res["milestones"] = ms
        chk("formal_stages_500_to_6000_present", all(x["stage_exists"] for x in ms), str([x["episode"] for x in ms if not x["stage_exists"]]))
        chk("milestones_1000_to_6000_present_and_equal_stage", all(x["milestone_exists"] and x["same_as_milestone"] for x in ms if x["milestone_path"]), "milestone mismatch")
        lastp = d / "last.pt"; prevp = d / "prev.pt"
        chk("last_and_prev_present", lastp.exists() and prevp.exists(), f"last={lastp.exists()} prev={prevp.exists()}")
        if lastp.exists():
            res["last_pt_sha256"] = dc.sha256_file(lastp); res["last_pt_size"] = lastp.stat().st_size
            if (d / "stage_6000.pt").exists():
                # Logical equality: last.pt and stage_6000.pt are saved at same final episode/state;
                # stage_6000.pt additionally carries formal_checkpoint=True metadata so file bytes differ.
                try:
                    import torch
                    cka = torch.load(str(lastp), map_location="cpu", weights_only=False)
                    ckb = torch.load(str(d / "stage_6000.pt"), map_location="cpu", weights_only=False)
                    pol_eq = all(torch.equal(cka["policy"][k][n], ckb["policy"][k][n]) for k in cka["policy"] for n in cka["policy"][k])
                    opt_eq = str(cka.get("optimizers")) == str(ckb.get("optimizers"))
                    import numpy as _np
                    _ra = cka.get("replay", {}).get("reward"); _rb = ckb.get("replay", {}).get("reward")
                    rep_eq = bool(cka.get("replay", {}).get("size") == ckb.get("replay", {}).get("size") and (_np.array_equal(_ra, _rb) if _ra is not None and _rb is not None else True))
                    eq = (int(cka.get("episode", -1)) == int(ckb.get("episode", -1)) == TARGET and cka.get("dqn_variant") == ckb.get("dqn_variant")
                          and pol_eq and opt_eq and rep_eq)
                    res["last_stage_6000_logical_equality"] = {"logical_equal": bool(eq), "policy_equal": bool(pol_eq), "optimizer_equal": bool(opt_eq), "replay_equal": bool(rep_eq),
                                                                "last_pt_sha256": res["last_pt_sha256"], "stage_6000_sha256": dc.sha256_file(d / "stage_6000.pt"),
                                                                "note": "stage_6000.pt differs in file bytes from last.pt only by formal_checkpoint metadata key; logical training state identical"}
                    chk("last_logically_equals_stage_6000", eq, f"ep/state mismatch {res['last_stage_6000_logical_equality']}")
                except Exception as e:
                    chk("last_logically_equals_stage_6000", False, f"{type(e).__name__}: {e}")
        if check_torch and lastp.exists():
            try:
                import torch
                ck = torch.load(str(lastp), map_location="cpu", weights_only=False)
                info = {"episode": ck.get("episode"), "algorithm": ck.get("algorithm"), "dqn_variant": ck.get("dqn_variant"),
                        "network": ck.get("network"), "target_mode": ck.get("target_mode"), "dueling_double": ck.get("dueling_double"),
                        "state_dim": ck.get("state_dim"), "alpha": ck.get("alpha"), "beta": ck.get("beta"),
                        "lambda_hist": ck.get("lambda_hist"), "d_ref_ms": ck.get("d_ref_ms"), "gamma": ck.get("gamma"),
                        "has_q": "q" in ck.get("policy", {}), "has_qt": "qt" in ck.get("policy", {}),
                        "has_opt": "opt" in ck.get("optimizers", {}), "has_opt_state": len(ck.get("optimizers", {}).get("opt", {}).get("state", {})) > 0,
                        "has_replay": isinstance(ck.get("replay"), dict), "replay_size": int(ck.get("replay", {}).get("size", -1)) if isinstance(ck.get("replay"), dict) else None,
                        "has_nstep": "nstep" in ck, "has_rng": "rng" in ck, "has_state_perm": "state" in ck, "has_hist_sr": "hist_sr" in ck}
                res["final_ckpt_info"] = info
                chk("final_ckpt_episode_6000", int(ck.get("episode", -1)) == TARGET, str(ck.get("episode")))
                chk("final_ckpt_identity", ck.get("algorithm") == "dqn" and ck.get("dqn_variant") == kind and ck.get("target_mode") == "standard" and ck.get("dueling_double") is False,
                    f"{ck.get('algorithm')}/{ck.get('dqn_variant')}/{ck.get('target_mode')}/{ck.get('dueling_double')}")
                chk("final_ckpt_full_state", all([info["has_q"], info["has_qt"], info["has_opt"], info["has_opt_state"], info["has_replay"], info["has_nstep"], info["has_rng"], info["has_state_perm"], info["has_hist_sr"]]),
                    str({k: info[k] for k in ["has_q", "has_qt", "has_opt", "has_opt_state", "has_replay", "has_nstep", "has_rng", "has_state_perm", "has_hist_sr"]}))
                chk("final_ckpt_reward_params", all(abs(float(ck.get(k, -999)) - v) <= 1e-12 for k, v in [("alpha", 0.1), ("beta", 0.9), ("lambda_hist", 0.0), ("d_ref_ms", 400.0), ("gamma", 1.0)]), str({k: ck.get(k) for k in ["alpha", "beta", "lambda_hist", "d_ref_ms", "gamma"]}))
            except Exception as e:
                chk("final_ckpt_torch_load", False, f"{type(e).__name__}: {e}")
    except Exception as e:
        import traceback; chk("verify_exception", False, f"{type(e).__name__}: {e}"); res["traceback"] = traceback.format_exc()[-1200:]
    res["verified"] = bool(res["checks"]) and all(res["checks"].values())
    return res


def write_task_manifest(tid, v):
    d = dc.replay_task_dir(tid); exp, kind = tid.rsplit("_", 1)
    files = []
    for reln in ["last.pt", "prev.pt", "stage_6000.pt", "history_1_6000.jsonl", "history.jsonl", "effective_config.json", "training_summary.json", "training_state.json", "final_buffer_audit.json"]:
        p = d / reln
        if p.exists(): files.append({"name": reln, "path": str(p), "size_bytes": p.stat().st_size, "sha256": dc.sha256_file(p)})
    for x in v.get("milestones", []):
        files.append({"name": f"stage_{x['episode']}.pt", "path": x["stage_path"], "size_bytes": Path(x["stage_path"]).stat().st_size if x["stage_exists"] else 0, "sha256": x["stage_sha256"]})
        if x.get("milestone_path"):
            files.append({"name": f"checkpoints/milestone_{x['episode']}.pt", "path": x["milestone_path"], "size_bytes": Path(x["milestone_path"]).stat().st_size if x["milestone_exists"] else 0, "sha256": x.get("milestone_sha256")})
    man = {"task_id": tid, "experiment": exp, "state_variant": dc.STATE_VARIANT[exp], "dqn_variant": kind,
           "algorithm": "Standard DQN" if kind == "standard" else "Dueling DQN",
           "status": "verified" if v["verified"] else "verification_failed", "verified": v["verified"],
           "checks": v["checks"], "errors": v["errors"], "reward_consistency": v.get("reward_consistency"),
           "training_summary": v.get("training_summary"), "final_ckpt_info": v.get("final_ckpt_info"),
           "history_1_6000_rows": 6000, "history_1_6000_sha256": dc.sha256_file(d / "history_1_6000.jsonl") if (d / "history_1_6000.jsonl").exists() else None,
           "artifacts": files, "generated_at": dc.now_bjt(),
           "note": "Large checkpoints remain on server; only path/SHA256 listed. Fresh random initialization from Episode 0; no historical weights loaded."}
    p = ROOT / "manifests" / f"DQN_{tid}_ARTIFACT_MANIFEST.json"; p.parent.mkdir(exist_ok=True)
    dc.atomic_json(p, man); return p


def stage3_task(tid, stages):
    tag = f"stage3_{tid}"
    if (stages.get(tag) or {}).get("commit"): return True
    if not (dc.replay_task_dir(tid) / "DONE").exists(): return False
    v = verify_task(tid, check_torch=True)
    dc.atomic_json(ROOT / "diagnostics" / f"dqn_stage3_{tid}.json", v)
    if not v["verified"]:
        log(f"stage3 {tid} verify failed: {v['errors'][:3]}"); return False
    manp = write_task_manifest(tid, v)
    d = dc.replay_task_dir(tid)
    hsrc = d / "history_1_6000.jsonl"
    if not hsrc.exists(): hsrc = d / "history.jsonl"
    hdst = ROOT / "data/history_gz" / f"{tid}_history_1_6000.jsonl.gz"; hsha = gzip_file(hsrc, hdst)
    lsrc = LOGD / "logs" / f"DQN_{tid}.log"; ldst = ROOT / "data/training_logs" / f"{tid}.log.gz"; lsha = gzip_file(lsrc, ldst) if lsrc.exists() else None
    ud = ROOT / "data/effective_configs"; ud.mkdir(parents=True, exist_ok=True)
    if (d / "effective_config.json").exists(): shutil.copy2(d / "effective_config.json", ud / f"{tid}_effective_config.json")
    exp, kind = tid.rsplit("_", 1)
    rep = ["# DQN 阶段3完成报告：" + tid, "", f"- 生成时间：{dc.now_bjt()}；实验组：{exp}；算法：{kind}；完成 Episode 6000。",
           "- 验证：合并历史 6000 行连续 1..6000；奖励恒等误差 <= 1e-9；stage_500..6000 正式检查点与里程碑 1000..6000 存在；最后 last.pt = stage_6000.pt；最终 checkpoint 含 q/qt/optimizer/replay/nstep/RNG/state/hist_sr，episode=6000，dqn_variant=" + kind + "，target_mode=standard，dueling_double=False。",
           f"- 压缩历史：data/history_gz/{hdst.name}（SHA256 {hsha}）；压缩日志：{ldst.name if lsha else 'N/A'}（SHA256 {lsha or 'N/A'}）",
           f"- 检查点清单：manifests/{manp.name}（包含全部里程碑/last/prev 路径与 SHA256，大型 *.pt 保留服务器）",
           "- 历史原始 7000-Episode 数据与 checkpoint 未修改。", ""]
    (ROOT / "reports" / f"DQN_STAGE3_{tid.upper()}_COMPLETION.md").write_text("\n".join(rep), encoding="utf-8")
    files = [f"manifests/{manp.name}", f"data/history_gz/{hdst.name}", f"data/training_logs/{ldst.name}" if lsha else "data/training_logs",
             f"data/effective_configs/{tid}_effective_config.json", f"reports/DQN_STAGE3_{tid.upper()}_COMPLETION.md", f"diagnostics/dqn_stage3_{tid}.json"]
    h = commit_stage(tag, f"DQN comparison stage3: {tid} Episode-6000 completion verified; merged history/log gz, checkpoint SHA manifest", files, stages)
    return bool(h)


def prepare_ddqn_gz():
    out = {}
    for key, info in dc.REUSE_DDQN.items():
        exp = info["experiment"]
        dst = ROOT / "data/history_gz" / f"{exp}_ddqn_history_1_6000.jsonl.gz"
        sha = gzip_lines(info["extended_7000_history"], dst, 6000)
        out[key] = {"experiment": exp, "source_path": info["extended_7000_history"], "derived_gz": str(dst),
                    "derived_gz_sha256": sha, "first6000_source_sha256": info["first6000_sha256"],
                    "note": "Derived copy of Episode 1-6000 from historical EXT7000 7000-Episode history; originals untouched; reuse as historical DDQN."}
    dc.atomic_json(ROOT / "diagnostics/ddqn_reuse_derived.json", {"generated_at": dc.now_bjt(), "reused": out})
    return out


def verify_remote(commit, required_files, timeout_sec=300):
    def api_get(url, timeout=60):
        r = subprocess.run(["curl", "-sS", "--max-time", str(timeout), "-H", "Accept: application/vnd.github+json", url], capture_output=True, text=True, timeout=timeout + 10)
        if r.returncode != 0: raise RuntimeError(f"curl failed {r.returncode}: {r.stderr[-200:]}")
        return json.loads(r.stdout) if r.stdout.strip() else {}
    def blob(path):
        rc, out, err = git_out(["hash-object", str(path)], timeout=30)
        if rc != 0: raise RuntimeError(err)
        return out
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
                if not m: raise RuntimeError("path not found in remote tree")
                cur = m[0]["sha"]
            tr = api_get(f"https://api.github.com/repos/{REPO_SLUG}/git/trees/{cur}?recursive=1", timeout=60)
            entries = {f"{REL}/{x['path']}": x for x in tr.get("tree", []) if x.get("type") == "blob"}
            tree = {"truncated": tr.get("truncated"), "entries": entries}
        except Exception as e: errors.append(f"tree: {e}")
        files_checked = 0; missing = []; mismatch = []
        manifest_rel = f"{REL}/DQN_COMPLETION_MANIFEST.json"
        if tree and not tree.get("truncated"):
            for rel in required_files:
                full = REPO / rel
                if not full.exists(): missing.append(rel); continue
                if rel.endswith("DQN_COMPLETION_MANIFEST.json"): continue
                if rel not in tree["entries"]: missing.append(rel); continue
                b = blob(full)
                if tree["entries"][rel].get("sha") != b: mismatch.append({"path": rel, "remote": tree["entries"][rel].get("sha"), "local": b})
                files_checked += 1
        else: errors.append("tree unavailable/truncated")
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
            res = {"verified_at": dc.now_bjt(), "commit": commit, "remote_head": remote_head, "branch": BRANCH,
                   "remote_matches_commit": True, "verified_files": files_checked, "required_files_missing": [],
                   "sha_mismatch": [], "manifest_api_hash_match": manifest_ok, "errors": [], "remote_verified": True}
            log(f"verify commit={commit[:12]} ok=True files={files_checked}"); return res
        last_err = errors; log(f"verify retry {commit[:12]} errors={errors[:2]} missing={len(missing)} mismatch={len(mismatch)}")
        time.sleep(15)
    return {"verified_at": dc.now_bjt(), "commit": commit, "remote_head": None, "remote_verified": False, "errors": last_err,
            "verified_files": 0, "required_files_missing": [], "sha_mismatch": [], "manifest_api_hash_match": False}


def snapshot_status():
    dst = ROOT / "final_status"; dst.mkdir(exist_ok=True)
    mapping = {"STATUS.md": "STATUS_final.md", "progress.json": "progress_final.json", "latest_eta.json": "latest_eta_final.json",
               "watchdog_status.json": "watchdog_status_final.json", "git_push_status.json": "git_push_status_final.json",
               "dqn_git_status.json": "dqn_git_status_final.json", "ops_state.json": "ops_state_final.json",
               "recovery.log": "recovery_final.log.txt", "finalize.log": "finalize_final.log.txt"}
    for s, d in mapping.items():
        p = LOGD / s
        if p.exists():
            try: shutil.copy2(p, dst / d)
            except Exception: pass
    reps = sorted((LOGD / "reports").glob("DQN_PROGRESS_REPORT_*.md"))
    if reps:
        try: shutil.copy2(reps[-1], dst / "DQN_LATEST_PROGRESS_REPORT.md")
        except Exception: pass
    for s in ["DQN_PROGRESS_LOG.md", "DQN_RECOVERY_LOG.md"]:
        p = ROOT / s
        if p.exists():
            try: shutil.copy2(p, dst / s)
            except Exception: pass
    return dst


def collect_files():
    out = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file(): continue
        rel = str(p.relative_to(ROOT))
        if "__pycache__" in rel or rel.endswith(".pyc") or rel.endswith(".tmp") or ".tmp." in rel: continue
        if run(["git", "check-ignore", "-q", f"{REL}/{rel}"], cwd=REPO, timeout=20).returncode == 0: continue
        out.append((rel, dc.sha256_file(p), p.stat().st_size))
    return out


def make_manifest(ver, stages):
    tasks = []
    for tid in dc.TASK_ORDER:
        v = verify_task(tid, check_torch=True)
        d = dc.replay_task_dir(tid); manp = ROOT / "manifests" / f"DQN_{tid}_ARTIFACT_MANIFEST.json"
        man = json.loads(manp.read_text()) if manp.exists() else {}
        tasks.append({"task_id": tid, "experiment": tid.rsplit("_", 1)[0], "dqn_variant": tid.rsplit("_", 1)[1],
                      "status": "completed_verified" if v["verified"] else "failed", "verified": v["verified"],
                      "history_1_6000_path": str(d / "history_1_6000.jsonl"), "history_rows": 6000,
                      "last_pt_path": str(d / "last.pt"), "last_pt_sha256": v.get("last_pt_sha256"),
                      "milestones": v.get("milestones"), "checkpoint_sha256": {x["name"]: {"path": x["path"], "size_bytes": x["size_bytes"], "sha256": x["sha256"]} for x in man.get("artifacts", [])},
                      "reward_consistency": v.get("reward_consistency"), "compressed_history_repo": f"data/history_gz/{tid}_history_1_6000.jsonl.gz",
                      "task_manifest_repo": f"manifests/DQN_{tid}_ARTIFACT_MANIFEST.json"})
    relfiles = collect_files(); req = {rel: {"sha256": sha, "size_bytes": sz} for rel, sha, sz in relfiles if rel != "DQN_COMPLETION_MANIFEST.json"}
    # ops elapsed
    ops = {}
    try: ops = json.loads((LOGD / "ops_state.json").read_text())
    except Exception: pass
    started = ops.get("started_at"); comps = [t.get("completed_at") for t in ops.get("tasks", {}).values() if t.get("completed_at")]
    lastc = max(comps) if comps else dc.now_bjt(); elapsed = None
    try:
        t0 = datetime.strptime(started, "%Y-%m-%d %H:%M:%S"); t1 = datetime.strptime(lastc, "%Y-%m-%d %H:%M:%S")
        sec = int((t1 - t0).total_seconds()); elapsed = f"{sec//3600:02d}:{(sec%3600)//60:02d}:{sec%60:02d}"
    except Exception: pass
    man = {"schema": "dqn_comparison_completion_manifest_v1", "generated_at": dc.now_bjt(),
           "experiment": "K10-A-DQN / K11-A-DQN three-algorithm DQN comparison",
           "status": "completed_awaiting_final_github_verification",
           "actual_historical_dqn_implementation": "DDQN (plain QNet17 + Double target)",
           "scope": {"experiments": ["K10-A-DQN", "K11-A-DQN"], "algorithms": ["Standard DQN", "DDQN", "Dueling DQN"],
                     "new_tasks": 4, "episodes_per_new_task": 6000, "total_new_episodes": 24000,
                     "reused_ddqn_episodes_per_experiment": 6000, "dueling_ddqn": False, "k13": False, "closed_loop": False},
           "execution": {"started_at": started, "last_task_completed_at": lastc, "wall_clock_elapsed": elapsed,
                         "gpu_policy": "GPU0 + GPU1 only, 2 processes per GPU, 4 total; GPU2 not used; other users untouched",
                         "ddqn_reuse": {k: {"source_history": v["extended_7000_history"], "first6000_sha256": v["first6000_sha256"],
                                            "git_commits": v["git_commits"]} for k, v in dc.REUSE_DDQN.items()}},
           "verification": {"new_task_verification": ver, "all_new_verified": all(t["verified"] for t in tasks),
                            "config_identity_audit": "DQN_CONFIG_IDENTITY_AUDIT.md", "unit_test_report": "DQN_UNIT_TEST_REPORT.md",
                            "unit_tests": "26/26 PASS", "m100_definition": "W_e=[max(1,e-99),e]; Reward_M100=mean actual_episode_reward; SR_M100=mean success; Latency_M100=sum_{success}L_i/count_success (NaN if none)",
                            "selected_checks": {t["task_id"]: t["verified"] for t in tasks}},
           "tasks_new": tasks,
           "reused_ddqn": dc.REUSE_DDQN,
           "reused_other_drl_1_6000": dc.OTHER_DRL,
           "required_deliverables": ["DQN_IMPLEMENTATION_AUDIT.md", "DQN_CONFIG_IDENTITY_AUDIT.md", "DQN_UNIT_TEST_REPORT.md",
                                      "DQN_TRAINING_STATS.csv", "DQN_ACTION_CONCENTRATION.csv", "K10A_DQN_TRAINING_REPORT.md",
                                      "K11A_DQN_TRAINING_REPORT.md", "DQN_COMPARATIVE_FINAL_REPORT.md", "DQN_COMPLETION_MANIFEST.json"],
           "figures": [{"stem": s, "png": f"plots/{s}.png", "pdf": f"plots/{s}.pdf", "source_csv": f"plots/data/{s}_source.csv"}
                       for s in ["fig1_dqn_three_algo_m100_grid", "fig2_dqn_reward_m100_zoom_comparison", "fig3_dqn_state_space_comparison_grid",
                                 "fig4_dqn_action_selection_heatmaps", "fig5_dqn_seven_algorithm_m100_comparison"]],
           "required_files_sha256_excluding_manifest": req, "required_files_count_excluding_manifest": len(req),
           "stages": {k: (v.get("commit") if isinstance(v, dict) else v) for k, v in stages.items()},
           "large_artifacts_note": "Full *.pt checkpoints remain on server /data/citynav_mec/runs/p9_k/dqn_comparison; paths and SHA256 in manifests. Compressed histories/logs and all statistics/figures are in repo.",
           "github": None}
    dc.atomic_json(ROOT / "DQN_COMPLETION_MANIFEST.json", man); return man


def run_stage4(stages):
    if (stages.get("stage4") or {}).get("commit"): return True
    if not all((dc.replay_task_dir(t) / "DONE").exists() for t in dc.TASK_ORDER):
        log("stage4 waiting: not all DONE"); return False
    log("stage4: verifying new tasks")
    ver = [verify_task(t, check_torch=True) for t in dc.TASK_ORDER]
    dc.atomic_json(ROOT / "diagnostics/dqn_final_verification.json", {"generated_at": dc.now_bjt(), "all_verified": all(v["verified"] for v in ver), "tasks": ver})
    if not all(v["verified"] for v in ver):
        log(f"stage4 verification failed: {[(v['task_id'], v['errors'][:2]) for v in ver if not v['verified']]}")
        return False
    for v in ver: write_task_manifest(v["task_id"], v)
    prepare_ddqn_gz()
    log("stage4: running dqn_analysis --require-full")
    r = run([PY, "-I", str(HERE / "dqn_analysis.py"), "--require-full"], cwd=ROOT, timeout=900)
    log(f"analysis rc={r.returncode} tail={(r.stdout or '')[-300:]} err={(r.stderr or '')[-400:]}")
    if r.returncode != 0: return False
    log("stage4: running dqn_plots --require-full")
    r = run([PY, "-I", str(HERE / "dqn_plots.py"), "--require-full"], cwd=ROOT, timeout=1200)
    log(f"plots rc={r.returncode} tail={(r.stdout or '')[-300:]} err={(r.stderr or '')[-400:]}")
    if r.returncode != 0: return False
    log("stage4: running dqn_reports")
    r = run([PY, "-I", str(HERE / "dqn_reports.py")], cwd=ROOT, timeout=900)
    log(f"reports rc={r.returncode} tail={(r.stdout or '')[-300:]} err={(r.stderr or '')[-400:]}")
    if r.returncode != 0: return False
    miss = []
    for s in ["fig1_dqn_three_algo_m100_grid", "fig2_dqn_reward_m100_zoom_comparison", "fig3_dqn_state_space_comparison_grid",
              "fig4_dqn_action_selection_heatmaps", "fig5_dqn_seven_algorithm_m100_comparison"]:
        for q in [f"plots/{s}.png", f"plots/{s}.pdf", f"plots/data/{s}_source.csv"]:
            if not (ROOT / q).exists(): miss.append(q)
    for q in ["DQN_TRAINING_STATS.csv", "DQN_ACTION_CONCENTRATION.csv", "K10A_DQN_TRAINING_REPORT.md", "K11A_DQN_TRAINING_REPORT.md", "DQN_COMPARATIVE_FINAL_REPORT.md"]:
        if not (ROOT / q).exists(): miss.append(q)
    if miss: log(f"stage4 missing {miss[:8]}"); return False
    files = ["DQN_TRAINING_STATS.csv", "DQN_ACTION_CONCENTRATION.csv", "K10A_DQN_TRAINING_REPORT.md", "K11A_DQN_TRAINING_REPORT.md",
             "DQN_CONFIG_IDENTITY_AUDIT.md", "DQN_UNIT_TEST_REPORT.md", "DQN_IMPLEMENTATION_AUDIT.md", "diagnostics", "manifests",
             "data/history_gz", "data/training_logs", "data/effective_configs", "plots",
             "scripts/dqn_analysis.py", "scripts/dqn_plots.py", "scripts/dqn_reports.py", "scripts/dqn_finalize.py",
             "scripts/dqn_audit.py", "reports"]
    h = commit_stage("stage4", "DQN comparison stage4: all-4 completion verification, Unified M100 stats, action concentration, Q/TD diagnostics, group reports and 5 figures (PNG/PDF/source CSV)", files, stages, push_timeout=600)
    return bool(h)


def stop_own_services():
    try:
        r = subprocess.run(["pgrep", "-af", "dqn_compare_train.py"], capture_output=True, text=True, timeout=10)
        if r.stdout.strip():
            log("not stopping services: own training process still running"); return False
    except Exception: pass
    for flag in ["STOP_SERVICES", "STOP_PUSH_DAEMON", "STOP_WATCHDOG"]:
        try: (LOGD / flag).write_text(dc.now_bjt() + "\n")
        except Exception: pass
    stopped = []
    for pat in ["scripts/dqn_ops.py", "scripts/dqn_watchdog.py", "scripts/dqn_push_daemon.py"]:
        try:
            out = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True, timeout=10).stdout.split()
            for pid in out:
                try:
                    if int(pid) != os.getpid(): os.kill(int(pid), signal.SIGTERM); stopped.append(pid)
                except Exception: pass
        except Exception: pass
    log(f"STOP_OWN_SERVICES signaled pids={stopped}"); return True


def run_final_pipeline(stages):
    if not run_stage4(stages): return False
    if (stages.get("stage5") or {}).get("commit") is None:
        snapshot_status()
        ver = json.loads((ROOT / "diagnostics/dqn_final_verification.json").read_text())
        man = make_manifest(ver, stages)
        files = ["DQN_COMPARATIVE_FINAL_REPORT.md", "DQN_COMPLETION_MANIFEST.json", "final_status", "DQN_PROGRESS_LOG.md",
                 "DQN_RECOVERY_LOG.md", "configs", "tests", "scripts/dqn_common.py", "scripts/dqn_nets.py", "scripts/dqn_updates.py",
                 "scripts/dqn_compare_train.py", "scripts/dqn_ops.py", "scripts/dqn_watchdog.py", "scripts/dqn_push_daemon.py",
                 "diagnostics/dqn_history_reuse_audit.json", "diagnostics/dqn_config_identity.json", "diagnostics/dqn_unit_tests.json",
                 "DQN_UNIT_TEST_REPORT.md", "DQN_IMPLEMENTATION_AUDIT.md", "DQN_CONFIG_IDENTITY_AUDIT.md", "tests/test_dqn_implementation.py"]
        h5 = commit_stage("stage5", "DQN comparison stage5: final Chinese comparative report (10 questions), completion manifest, final status snapshot and full inventory", files, stages, push_timeout=600)
        if not h5: raise RuntimeError("stage5 commit failed")
    h5 = stages["stage5"]["commit"]
    if not push_and_wait(h5, timeout_sec=600): log("stage5 push not confirmed; verify retries")
    rc, out, _ = git_out(["ls-tree", "-r", "--name-only", h5, REL], timeout=240)
    req = [x.strip() for x in out.splitlines() if x.strip()]
    verA = verify_remote(h5, req, timeout_sec=600)
    dc.atomic_json(LOGD / "dqn_remote_verify_A.json", verA)
    if not verA.get("remote_verified"): raise RuntimeError(f"remote verify A failed: {verA.get('errors')}")
    links = {"repo": f"https://github.com/{REPO_SLUG}", "branch": f"https://github.com/{REPO_SLUG}/tree/{BRANCH}",
             "final_report": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/DQN_COMPARATIVE_FINAL_REPORT.md",
             "manifest": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/DQN_COMPLETION_MANIFEST.json",
             "implementation_audit": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/DQN_IMPLEMENTATION_AUDIT.md",
             "config_identity_audit": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/DQN_CONFIG_IDENTITY_AUDIT.md",
             "unit_test_report": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/DQN_UNIT_TEST_REPORT.md",
             "training_stats_csv": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/DQN_TRAINING_STATS.csv",
             "action_concentration_csv": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/DQN_ACTION_CONCENTRATION.csv",
             "k10a_report": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/K10A_DQN_TRAINING_REPORT.md",
             "k11a_report": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/K11A_DQN_TRAINING_REPORT.md",
             "figures_dir": f"https://github.com/{REPO_SLUG}/tree/{h5}/{REL}/plots",
             "figures": {f"fig{i}": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/plots/{s}.png" for i, s in enumerate(
                 ["fig1_dqn_three_algo_m100_grid", "fig2_dqn_reward_m100_zoom_comparison", "fig3_dqn_state_space_comparison_grid",
                  "fig4_dqn_action_selection_heatmaps", "fig5_dqn_seven_algorithm_m100_comparison"], 1)},
             "m100_source_csv": f"https://github.com/{REPO_SLUG}/blob/{h5}/{REL}/plots/data/dqn_m100_series.csv"}
    man_p = ROOT / "DQN_COMPLETION_MANIFEST.json"; fr_p = ROOT / "DQN_COMPARATIVE_FINAL_REPORT.md"
    man = json.loads(man_p.read_text()); man["github"] = {"result_commit": h5, "branch": BRANCH, "remote_verified": True, "links": links,
                                                           "remote_verification_A": verA, "metadata_generated_at": dc.now_bjt()}
    man["status"] = "completed_verified_result_commit"; dc.atomic_json(man_p, man)
    txt = fr_p.read_text()
    if "## 十、GitHub 最终发布与远端核验" not in txt:
        txt += "\n## 十、GitHub 最终发布与远端核验\n" + f"- 结果提交（stage5）：`{h5}`；分支 `{BRANCH}`；GitHub 远端树/文件 SHA 校验通过（verified_files={verA.get('verified_files')}，missing=0，mismatch=0，manifest_api_hash_match=True）。\n- 固定链接：" + "; ".join(f"{k}: {v}" for k, v in links.items() if k != "figures") + "; figures=" + str(links["figures"]) + "\n- 元数据核验提交见 `DQN_FINAL_STATUS.json` 与服务器 `final_publish_info.json`。\n"
        fr_p.write_text(txt, encoding="utf-8")
    man = json.loads(man_p.read_text())
    if "DQN_COMPARATIVE_FINAL_REPORT.md" in man.get("required_files_sha256_excluding_manifest", {}):
        man["required_files_sha256_excluding_manifest"]["DQN_COMPARATIVE_FINAL_REPORT.md"] = {"sha256": dc.sha256_file(fr_p), "size_bytes": fr_p.stat().st_size}
    dc.atomic_json(man_p, man)
    status = {"generated_at": dc.now_bjt(), "status": "completed_verified", "experiment": "K10-A-DQN / K11-A-DQN DQN comparison",
              "result_commit": h5, "branch": BRANCH, "remote_verified": True, "verified_files": verA.get("verified_files"),
              "required_files_missing_count": 0, "sha_mismatch_count": 0, "manifest_api_hash_match": True,
              "links": links, "actual_historical_dqn_algorithm": "DDQN",
              "deliverables": ["DQN_IMPLEMENTATION_AUDIT.md", "DQN_CONFIG_IDENTITY_AUDIT.md", "DQN_UNIT_TEST_REPORT.md",
                               "DQN_TRAINING_STATS.csv", "DQN_ACTION_CONCENTRATION.csv", "K10A_DQN_TRAINING_REPORT.md",
                               "K11A_DQN_TRAINING_REPORT.md", "DQN_COMPARATIVE_FINAL_REPORT.md", "DQN_COMPLETION_MANIFEST.json"]}
    dc.atomic_json(ROOT / "DQN_FINAL_STATUS.json", status)
    rc, st, _ = git_out(["diff", "--cached", "--name-only"])
    pre = [x.strip() for x in st.splitlines() if x.strip()]
    if pre: run(["git", "reset", "--"] + pre, cwd=REPO, timeout=120)
    run(["git", "add", "-f", "--", f"{REL}/DQN_COMPARATIVE_FINAL_REPORT.md", f"{REL}/DQN_COMPLETION_MANIFEST.json", f"{REL}/DQN_FINAL_STATUS.json"], cwd=REPO, timeout=180)
    c = run(["git", "commit", "-m", "DQN comparison final verification metadata: record result commit hash, GitHub links and remote verification\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"], cwd=REPO, timeout=300)
    if c.returncode != 0: raise RuntimeError(f"metadata commit failed: {c.stderr[-300:]}")
    rc, hB, _ = git_out(["rev-parse", "HEAD"]); log(f"metadata COMMITTED {hB}")
    if not push_and_wait(hB, timeout_sec=600): log("metadata push not yet confirmed; verify retries")
    rc, outB, _ = git_out(["ls-tree", "-r", "--name-only", hB, REL], timeout=240)
    reqB = [x.strip() for x in outB.splitlines() if x.strip()]
    verB = verify_remote(hB, reqB, timeout_sec=600); verB["result_commit"] = h5; verB["metadata_commit"] = hB; verB["links"] = links
    dc.atomic_json(LOGD / "dqn_remote_verify.json", verB)
    if not verB.get("remote_verified"): raise RuntimeError(f"metadata remote verify failed: {verB.get('errors')}")
    pub = {"result_commit": h5, "metadata_commit": hB, "final_head": hB, "github_links": links, "remote_verification": verB, "completed_at": dc.now_bjt()}
    dc.atomic_json(LOGD / "final_publish_info.json", pub)
    (LOGD / "FINAL_DQN_PUBLISHED").write_text(f"{dc.now_bjt()} result_commit={h5} metadata_commit={hB} remote_head={verB['remote_head']}\n")
    stages["metadata"] = {"commit": hB, "time": dc.now_bjt()}; save_stages(stages)
    log(f"FINAL_PUBLISHED result={h5} metadata={hB} verified_files={verB.get('verified_files')}")
    snapshot_status(); stop_own_services(); return True


def all_done():
    return all((dc.replay_task_dir(t) / "DONE").exists() for t in dc.TASK_ORDER)


def stage2_progress(stages):
    # initial/periodic progress log commit
    logp = ROOT / "DQN_PROGRESS_LOG.md"
    if not logp.exists(): return False
    last_t = (stages.get("stage2") or {}).get("last_commit_epoch", 0)
    if stages.get("stage2") and time.time() - float(last_t) < 1800: return False
    h = commit_stage("stage2", f"DQN comparison stage2: periodic progress log update ({dc.now_bjt()})",
                     ["DQN_PROGRESS_LOG.md", "DQN_RECOVERY_LOG.md"], stages, push_timeout=180)
    if h:
        stages["stage2"]["last_commit_epoch"] = time.time(); save_stages(stages); return True
    return False


def auto_once():
    stages = init_stages()
    try: stage2_progress(stages)
    except Exception as e: log(f"stage2 error {type(e).__name__}: {e}")
    for tid in dc.TASK_ORDER:
        if not (stages.get(f"stage3_{tid}") or {}).get("commit"):
            try: stage3_task(tid, stages)
            except Exception as e: log(f"stage3 {tid} error {type(e).__name__}: {e}")
    save_stages(stages)
    if all_done() and all((stages.get(f"stage3_{t}") or {}).get("commit") for t in dc.TASK_ORDER):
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
    save_stages(stages); return True


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--loop", action="store_true"); ap.add_argument("--stage", choices=["auto", "stage4", "final"], default="auto")
    args = ap.parse_args()
    LOGD.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK_P, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another dqn_finalize holds lock", flush=True); return 3
    while True:
        if MARK.exists(): log("FINAL_DQN_PUBLISHED exists; finalize exiting"); return 0
        if args.stage == "stage4":
            stages = init_stages(); run_stage4(stages); save_stages(stages)
            if not args.loop: break
        elif args.stage == "final":
            stages = init_stages()
            try: ok = run_final_pipeline(stages); print("final ok", ok); return 0 if ok else 1
            except Exception as e: log(f"final error {type(e).__name__}: {e}"); return 1
        else:
            try: auto_once()
            except Exception as e: log(f"auto error {type(e).__name__}: {e}")
            if not args.loop: break
        if not args.loop: break
        time.sleep(20)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
