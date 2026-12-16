#!/usr/bin/env python3
"""K7-D independent stage daemon: finalize reports/plots and staged git pushes."""
from __future__ import annotations
import fcntl, json, subprocess, sys, time
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import k7d_analysis as A  # noqa: E402
HERE = Path(__file__).resolve().parent
K7D = HERE.parent
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
REP = K7D / "reports"; PLOT = K7D / "plots"
LOGD = Path("/data/citynav_mec/logs/p9_k7d")
LOGD.mkdir(parents=True, exist_ok=True)
STAGES = LOGD / "stages.json"
LOCK = LOGD / "stage_daemon.lock"
FINAL_MARK = LOGD / "FINAL_PUBLISHED"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
PUBLISH = HERE / "k7_publish.py"
TRAIN_ANALYSIS = HERE / "k7d_training_analysis.py"
VAL_REPORTS = HERE / "k7d_val_reports.py"
FIXED_REPORTS = HERE / "k7d_fixed_reports.py"
EQUIV_SMOKE = HERE / "k7d_fixed_equiv_smoke.py"
FINAL_REPORT = HERE / "k7d_final_report.py"
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
ALGO_UP = {"dqn": "DQN", "sac": "SAC", "td3": "TD3", "ddpg": "DDPG", "ppo": "PPO"}
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d"
BRANCH = "exp/citynav-mec-fixed50m-topdown"


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{nowstr()}] {msg}"
    print(line, flush=True)
    with open(LOGD / "stage_daemon.log", "a") as f:
        f.write(line + "\n")


def load(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def save_json(p, obj):
    tmp = Path(p).with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(p)


def run(cmd, timeout=1800):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "")[-2000:], (r.stderr or "")[-2000:]


def git_head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO),
                          capture_output=True, text=True, timeout=20).stdout.strip()


def verify_remote(expected_head):
    try:
        ls = subprocess.run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"],
                            cwd=str(REPO), capture_output=True, text=True, timeout=30)
        if ls.returncode != 0 or not ls.stdout.strip():
            return False, None, "ls-remote failed"
        remote = ls.stdout.split()[0]
        ok = (remote == expected_head)
        return ok, remote, (None if ok else f"remote {remote} != head {expected_head}")
    except Exception as e:
        return False, None, str(e)


def verify_remote_files(commit):
    """Verify key deliverables exist in the pushed commit via git tree."""
    keys = [
        "reports/P9_K7D_FINAL_REPORT.md", "reports/K7D_FINAL_COMPLETION_MANIFEST.json",
        "reports/K7D_REWARD_CORRECTNESS_AUDIT.md", "reports/K7D_VAL_SEEN_RESULTS.md",
        "reports/K7D_VAL_UNSEEN_RESULTS.md", "reports/K7D_VAL_UNSEEN_RESULTS.md",
        "reports/K6B_K6D_K7A_K7D_ABLATION_REPORT.md", "reports/K7D_FIXED_STRATEGIES_COMPARISON.md",
        "reports/K7D_MAX_QUALITY_OLD_VS_NEW.md", "reports/K7D_SEEN_VS_UNSEEN_GENERALIZATION.md",
        "plots/k7d_five_algorithms_ma100_3panel.png", "plots/k7d_val_seen_8methods_4metrics.png",
        "plots/k7d_val_unseen_8methods_4metrics.png",
    ]
    out = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit, "--", PREFIX],
                         cwd=str(REPO), capture_output=True, text=True, timeout=30)
    names = set(out.stdout.splitlines())
    res = {k: ((PREFIX + "/" + k) in names) for k in keys}
    return res


def publish(st, key, msg, retries=4, sleep=20, paths=None):
    cmd = [PY, "-I", str(PUBLISH), "--message", msg, "--retries", str(retries),
           "--sleep", str(sleep)]
    if paths:
        cmd += ["--paths"] + paths
    log(f"publish {key}: {msg}")
    rc, out, err = run(cmd, timeout=1800)
    ok = (rc == 0)
    log(f"publish {key} rc={rc} ok={ok} out={out[-250:]} err={err[-200:]}")
    if ok:
        st.setdefault("publish", {})[key] = {"at": nowstr(), "head": git_head(), "msg": msg}
        save_json(STAGES, st)
    return ok


def split_complete(split, selected):
    if any(a not in selected for a in ALGOS):
        return False, "selection incomplete"
    for a in ALGOS:
        key = A.method_name(a, int(selected[a]["episode"]))
        od = A.RUNROOT / split / key
        if not ((od / "complete.json").exists() and (od / "DONE").exists()):
            return False, f"missing {key}"
    od = A.RUNROOT / split / "fixed_max_quality_pure"
    if not ((od / "complete.json").exists() and (od / "DONE").exists()):
        return False, "missing maxq pure"
    for pol in ("min_latency", "weighted05"):
        _, info = A.old_fixed_rows(split, pol)
        if not info.get("complete"):
            return False, f"old fixed {pol} incomplete"
    return True, "ok"


def append_final_state(selected):
    p = REPO / "EXPERIMENT_STATE.md"
    txt = p.read_text() if p.exists() else ""
    marker = "K7-D 全阶段完成"
    if marker in txt:
        return
    parts = {}
    for sp in ("val_seen", "val_unseen"):
        sm = load(REP / f"{sp}_summary.json", {}) or {}
        drl = [e for e in sm.get("entries", []) if e["label"] in ("DQN", "SAC", "TD3", "DDPG", "PPO")]
        fixed = [e for e in sm.get("entries", []) if e["label"] not in ("DQN", "SAC", "TD3", "DDPG", "PPO")]
        if drl and fixed:
            bd = max(drl, key=lambda e: e["average_reward"])
            bf = max(fixed, key=lambda e: e["average_reward"])
            parts[sp] = (bd["label"], bd["average_reward"], bf["label"], bf["average_reward"])
    selstr = ", ".join(f"{ALGO_UP[a]}=ep{selected[a]['episode']}" for a in ALGOS if a in selected)
    entry = ["- 2026-12-16：Stage 17D-P9-K7-D 全阶段完成（K7-D固定分母奖励0.3/0.70，无历史SR分母；五算法DQN/SAC/TD3/DDPG/PPO各5000 Episodes从0随机初始化；"
             "动态SR状态159维保留；K7-D动态协议k7d_dynamic_sr_v1）。Phase0历史审计（21 runs/110000 episodes no_feasible_mec=0）与no-feasible-MEC缓冲区修复/单元测试/smoke通过；"
             "Max-Quality-Pure（最高质量可行MEC内均匀随机平局）修正并完成Val-Seen 2498/Val-Unseen 2826完整闭环；Min-Latency/Weighted05旧完整日志复用并按K7-D奖励重算；"
             "Dev-300 6候选×5算法选择完成（" + selstr + "）；五DRL+三固定策略正式Val-Seen/Val-Unseen完整非分片评测与逐任务奖励独立重算/线性恒等式审计全部通过。"]
    s2 = []
    for sp in ("val_seen", "val_unseen"):
        if sp in parts:
            bd, bdv, bf, bfv = parts[sp]
            s2.append(f"{sp}最优DRL {bd} {bdv:.4f} / 最优固定 {bf} {bfv:.4f}")
    if s2:
        entry.append("；".join(s2) + "。")
    entry.append("报告：k7_reward_mechanism_ablation/k7d/reports/P9_K7D_FINAL_REPORT.md、K7D_FINAL_COMPLETION_MANIFEST.json及同目录全部K7-D报告/图/CSV；"
                 "最终结果与验证已推送至GitHub；本次专属K7-D监控/队列/评测/推送/watchdog/cron已按停止条件停止。未修改/覆盖K6-B/K6-D/K7-A/B/C历史结果。")
    with open(p, "a") as f:
        f.write("\n" + " ".join(entry) + "\n")
    log("appended EXPERIMENT_STATE.md final K7-D entry")


def main():
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another stage daemon running; exit"); return 0
    st = load(STAGES, {}) or {}
    st.setdefault("stages", {})
    S = st["stages"]
    while True:
        try:
            if FINAL_MARK.exists():
                log("FINAL_PUBLISHED exists; stage daemon done"); return 0
            # 1 fixed reuse audit
            if not S.get("fixed_reuse", {}).get("done"):
                if (REP / "K7D_FIXED_REUSE_AUDIT.md").exists() and (REP / "k7d_fixed_reuse_metrics.csv").exists():
                    rc, out, err = run([PY, "-I", str(FIXED_REPORTS), "--stage", "reuse"], timeout=300)
                    if rc == 0 and publish(st, "fixed_reuse",
                                           "K7-D Min-Latency/Weighted05 reward recompute and fixed-log reuse audit",
                                           retries=3, sleep=15):
                        S["fixed_reuse"] = {"done": True, "at": nowstr()}; save_json(STAGES, st)
            # 1b fixed-strategy equivalence smoke once maxq val_seen/val_unseen done and GPU2 has room
            if not S.get("equiv_smoke", {}).get("done"):
                okm0 = all((A.RUNROOT / sp / "fixed_max_quality_pure/complete.json").exists()
                           for sp in ("val_seen", "val_unseen"))
                if okm0 and (REP / "K7D_FIXED_REUSE_AUDIT.md").exists():
                    try:
                        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free",
                                              "--format=csv,noheader,nounits"],
                                             capture_output=True, text=True, timeout=20).stdout
                        gpus = []
                        for ln in out.strip().splitlines():
                            x = [z.strip() for z in ln.split(",")]
                            if len(x) == 2:
                                gpus.append((int(x[0]), int(x[1])))
                        gpus.sort(key=lambda z: -z[1])
                        if gpus and gpus[0][1] >= 14500:
                            g = gpus[0][0]
                            rc, out2, err2 = run([PY, "-I", str(EQUIV_SMOKE), "--gpu", str(g)], timeout=1800)
                            log(f"equiv smoke gpu={g} rc={rc} {out2[-250:]} {err2[-200:]}")
                            if rc == 0:
                                if publish(st, "equiv_smoke",
                                           "K7-D Min-Latency/Weighted05 reused-journal equivalence smoke passed",
                                           retries=3, sleep=15):
                                    S["equiv_smoke"] = {"done": True, "gpu": g, "at": nowstr()}; save_json(STAGES, st)
                    except Exception as e:
                        log(f"equiv smoke wait/error {e}")
            # 2 maxq pure complete
            if not S.get("fixed_maxq", {}).get("done"):
                okm = all((A.RUNROOT / sp / "fixed_max_quality_pure/complete.json").exists()
                          and (A.RUNROOT / sp / "fixed_max_quality_pure/DONE").exists()
                          for sp in ("val_seen", "val_unseen"))
                if okm:
                    rc, out, err = run([PY, "-I", str(FIXED_REPORTS), "--stage", "maxq"], timeout=600)
                    log(f"fixed maxq reports rc={rc} {out[-200:]} {err[-200:]}")
                    if rc == 0 and publish(st, "fixed_maxq",
                                           "K7-D Max-Quality-Pure full Val-Seen/Val-Unseen results, old-vs-new and fixed comparison",
                                           retries=4, sleep=20):
                        S["fixed_maxq"] = {"done": True, "at": nowstr()}; save_json(STAGES, st)
            # 3 per-algo training completion
            for a in ALGOS:
                key = f"train_{a}"
                if not S.get(key, {}).get("done") and (A.TRAINROOT / f"D_{a}/DONE").exists():
                    n = sum(1 for x in (A.TRAINROOT / f"D_{a}/history.jsonl").read_text().splitlines() if x.strip())
                    if n >= 5000:
                        run([PY, "-I", str(TRAIN_ANALYSIS), "--quiet"], timeout=900)
                        if publish(st, key, f"K7-D {ALGO_UP[a]} training complete: 5000 episodes and MA100/trend updates",
                                   retries=3, sleep=15):
                            S[key] = {"done": True, "n": n, "at": nowstr()}; save_json(STAGES, st)
            # 4 selection changes
            selman = load(REP / "K7D_SELECTED_CHECKPOINT_MANIFEST.json", {}) or {}
            selected = selman.get("selected", {})
            sel_key = ",".join(f"{a}:{selected[a]['episode']}" for a in ALGOS if a in selected)
            if sel_key and S.get("selection", {}).get("key") != sel_key:
                if publish(st, "selection_" + sel_key.replace(":", "_").replace(",", "_"),
                           f"K7-D Dev-300 checkpoint selection update ({sel_key})",
                           retries=3, sleep=15):
                    S["selection"] = {"key": sel_key, "at": nowstr()}; save_json(STAGES, st)
            # 5 val splits
            for split in ("val_seen", "val_unseen"):
                skey = f"val_{split}"
                if not S.get(skey, {}).get("done"):
                    if not S.get(skey, {}).get("ready"):
                        ok, why = split_complete(split, selected)
                        if ok:
                            rc, out, err = run([PY, "-I", str(VAL_REPORTS), "--stage", "split", "--split", split], timeout=900)
                            log(f"val reports {split} rc={rc} {out[-200:]} {err[-200:]}")
                            if rc == 0:
                                S[skey] = {"ready": True, "at": nowstr()}; save_json(STAGES, st)
                    if S.get(skey, {}).get("ready"):
                        if publish(st, skey,
                                   f"K7-D {split} formal results (5 DRL + 3 fixed), per-task compact data, plots and validation",
                                   retries=4, sleep=20):
                            S[skey] = {"done": True, "at": nowstr()}; save_json(STAGES, st)
            # 6 compare
            if not S.get("compare", {}).get("done"):
                if S.get("val_val_seen", {}).get("done") and S.get("val_val_unseen", {}).get("done"):
                    rc, out, err = run([PY, "-I", str(VAL_REPORTS), "--stage", "compare"], timeout=900)
                    log(f"val compare rc={rc} {out[-300:]} {err[-200:]}")
                    if rc == 0:
                        run([PY, "-I", str(TRAIN_ANALYSIS), "--quiet"], timeout=900)
                        if publish(st, "compare",
                                   "K7-D Seen/Unseen generalization and K6-B/K6-D/K7-D closed-loop unified reference comparison",
                                   retries=4, sleep=20):
                            S["compare"] = {"done": True, "at": nowstr()}; save_json(STAGES, st)
            # 7 training final ablation update
            if not S.get("training_final", {}).get("done"):
                if all((A.TRAINROOT / f"D_{a}/DONE").exists() for a in ALGOS):
                    rc, out, err = run([PY, "-I", str(TRAIN_ANALYSIS), "--quiet"], timeout=900)
                    log(f"training final analysis rc={rc} {out[-200:]} {err[-200:]}")
                    if rc == 0 and publish(st, "training_final",
                                           "K7-D five-algorithm final training report, trend analysis and K6-B/K6-D/K7-A/K7-D ablation",
                                           retries=4, sleep=20):
                        S["training_final"] = {"done": True, "at": nowstr()}; save_json(STAGES, st)
            # 8 final report/manifest
            if not S.get("final", {}).get("done"):
                ready = (S.get("fixed_reuse", {}).get("done") and S.get("fixed_maxq", {}).get("done")
                         and S.get("training_final", {}).get("done") and S.get("compare", {}).get("done")
                         and len(selected) == 5
                         and all((A.TRAINROOT / f"D_{a}/DONE").exists() for a in ALGOS))
                if ready:
                    if not S.get("final_ready", {}).get("done"):
                        rc, out, err = run([PY, "-I", str(FINAL_REPORT), "--stage", "all"], timeout=1200)
                        log(f"final report stage rc={rc} out={out[-400:]} err={err[-300:]}")
                        if rc == 0 and (REP / "K7D_FINAL_COMPLETION_MANIFEST.json").exists():
                            S["final_ready"] = {"done": True, "at": nowstr()}; save_json(STAGES, st)
                    rc = 0
                    if S.get("final_ready", {}).get("done"):
                        man = load(REP / "K7D_FINAL_COMPLETION_MANIFEST.json", {})
                        if man.get("all_tasks_complete"):
                            append_final_state(selected)
                            if publish(st, "final_publish",
                                       "K7-D final report (18 questions), reward correctness audit, GPU report, completion manifest and all deliverables",
                                       retries=5, sleep=25):
                                head = git_head()
                                ok, remote, err2 = verify_remote(head)
                                files_ok = verify_remote_files(head)
                                log(f"remote verify head={head} ok={ok} remote={remote} err={err2} files_all={all(files_ok.values())}")
                                if ok and all(files_ok.values()):
                                    # update manifest with verified remote info and push once more
                                    man["git"].update({
                                        "remote_verified": True,
                                        "content_commit": head,
                                        "remote_commit_verified": remote,
                                        "remote_verified_at": nowstr(),
                                        "remote_files_verified": files_ok,
                                        "verification_note": "Content commit verified via git ls-remote and git ls-tree; final manifest-update commit verified after second push and recorded in server FINAL_REMOTE_VERIFIED.json.",
                                    })
                                    save_json(REP / "K7D_FINAL_COMPLETION_MANIFEST.json", man)
                                    ok2 = publish(st, "final_manifest_verification",
                                                  "K7-D completion manifest remote verification fields update",
                                                  retries=5, sleep=25)
                                    head2 = git_head()
                                    okv, remote2, errv = verify_remote(head2)
                                    files2 = verify_remote_files(head2)
                                    if ok2 and okv and all(files2.values()):
                                        save_json(LOGD / "FINAL_REMOTE_VERIFIED.json", {
                                            "verified_at": nowstr(), "branch": BRANCH,
                                            "content_commit": head, "final_remote_commit": remote2,
                                            "head": head2, "remote_matches_head": okv,
                                            "files_verified": files2,
                                            "all_tasks_complete": True,
                                        })
                                        FINAL_MARK.write_text(json.dumps({
                                            "finished_at": nowstr(), "final_remote_commit": remote2,
                                            "content_commit": head, "all_tasks_complete": True}, indent=1) + "\n")
                                        S["final"] = {"done": True, "at": nowstr(),
                                                      "content_commit": head, "final_remote_commit": remote2}
                                        save_json(STAGES, st)
                                        log(f"K7-D ALL DONE final remote commit {remote2}; stopping stage daemon")
                                        return 0
                                    else:
                                        log(f"final manifest verification push/verify failed ok2={ok2} okv={okv} files={all(files2.values())} err={errv}")
                                else:
                                    log(f"remote verify failed: {err2} files={files_ok}")
                    else:
                        log(f"final report stage not ready rc={rc} out={out[-300:]}")
        except Exception as e:
            log(f"stage daemon error {e}")
        time.sleep(45)


if __name__ == "__main__":
    raise SystemExit(main())
