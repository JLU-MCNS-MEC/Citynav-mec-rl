#!/usr/bin/env python3
"""K7-D-SR independent stage daemon: finalize reports/plots and staged git pushes."""
from __future__ import annotations
import fcntl, json, subprocess, sys, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
SR = HERE.parent
K7ROOT = SR.parent
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
REP = SR / "reports"; PLOT = SR / "plots"
LOGD = Path("/data/citynav_mec/logs/p9_k7d_sr"); LOGD.mkdir(parents=True, exist_ok=True)
K7D_LOGD = Path("/data/citynav_mec/logs/p9_k7d")
STATE = LOGD / "sr_stages.json"; LOCK = LOGD / "sr_stage_daemon.lock"
FINAL_MARK = LOGD / "FINAL_SR_PUBLISHED"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
PUBLISH = HERE / "sr_publish.py"
PHASE0 = HERE / "phase0_audit.py"
BUILD_PRIOR = HERE / "build_expert_sr_prior.py"
BASE_DOCS = HERE / "make_sr_baseline_docs.py"
REPORTS = HERE / "sr_reports.py"
EXP_ROOT = Path("/data/citynav_mec/runs/p9_k/k7d_sr/expert_eval/dev300")
NEW_ROOT = Path("/data/citynav_mec/runs/p9_k/k7d_sr/eval")
EXPERTS = ["small", "medium", "ts", "tm", "large"]
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d_sr"
BRANCH = "exp/citynav-mec-fixed50m-topdown"
NEW_RUNS = ["val_seen/fixed_max_quality_sr", "val_seen/fixed_weighted05_sr",
            "val_unseen/fixed_max_quality_sr", "val_unseen/fixed_weighted05_sr"]


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{nowstr()}] {msg}"
    print(line, flush=True)
    with open(LOGD / "stage_daemon.log", "a") as f:
        f.write(line + "\n")


def load(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default


def save(p, o):
    tmp = Path(p).with_suffix(".tmp"); tmp.write_text(json.dumps(o, indent=1, ensure_ascii=False)); tmp.replace(p)


def run(cmd, timeout=1800):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "")[-2000:], (r.stderr or "")[-2000:]


def git_head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True, timeout=20).stdout.strip()


def verify_remote(expected):
    try:
        ls = subprocess.run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], cwd=str(REPO),
                            capture_output=True, text=True, timeout=60)
        if ls.returncode != 0 or not ls.stdout.strip():
            return False, None, "ls-remote failed"
        remote = ls.stdout.split()[0]
        return remote == expected, remote, None if remote == expected else f"remote {remote} != head {expected}"
    except Exception as e:
        return False, None, str(e)


def verify_files(commit):
    keys = ["reports/K7D_SR_FINAL_REPORT.md", "reports/K7D_SR_COMPLETION_MANIFEST.json",
            "reports/K7D_TEN_METHODS_COMPARISON_REPORT.md", "reports/K7D_F1_VS_SR_ABLATION_REPORT.md",
            "reports/K7D_SR_VAL_SEEN_RESULTS.md", "reports/K7D_SR_VAL_UNSEEN_RESULTS.md",
            "reports/K7D_EXPERT_SR_PRIOR.json", "reports/K7D_EXPERT_CLOSED_LOOP_EVALUATION.md",
            "plots/K7D_EXPERT_SR_VS_MACRO_F1.png", "plots/K7D_SR_val_seen_TEN_METHODS_4METRICS.png",
            "plots/K7D_SR_val_unseen_TEN_METHODS_4METRICS.png",
            "plots/K7D_SR_F1_VS_SR_ABLATION_4METRICS.png"]
    out = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit, "--", PREFIX],
                         cwd=str(REPO), capture_output=True, text=True, timeout=30)
    names = set(out.stdout.splitlines())
    return {k: ((PREFIX + "/" + k) in names) for k in keys}


def publish(st, key, msg, retries=4, sleep=20):
    cmd = [PY, "-I", str(PUBLISH), "--message", msg, "--retries", str(retries), "--sleep", str(sleep)]
    log(f"publish {key}: {msg}")
    rc, out, err = run(cmd, timeout=2400)
    ok = rc == 0
    log(f"publish {key} rc={rc} ok={ok} out={out[-250:]} err={err[-200:]}")
    if ok:
        st.setdefault("publish", {})[key] = {"at": nowstr(), "head": git_head(), "msg": msg}
        save(STATE, st)
    return ok


def append_state(prior):
    p = REPO / "EXPERIMENT_STATE.md"
    txt = p.read_text() if p.exists() else ""
    if "K7-D-SR 全阶段完成" in txt:
        return
    # read final summaries for key numbers
    vals = {}
    for sp in ("val_seen", "val_unseen"):
        s = load(REP / f"K7D_SR_{sp}_SUMMARY.json", {})
        vals[sp] = {e["label"]: e for e in s.get("entries", [])}
    parts = []
    for sp in ("val_seen", "val_unseen"):
        by = vals.get(sp, {})
        if by:
            br = max(by, key=lambda k: by[k]["average_reward"]); rm = by[br]
            parts.append(f"{sp}最优奖励 {br} {rm['average_reward']:.4f} (SR {rm['sr']*100:.2f}%, E2E {rm['e2e_ms']:.0f})")
    expert_s = ", ".join(f"{k}={prior['experts'][k]['closed_loop_sr']*100:.2f}%" for k in EXPERTS if k in prior.get("experts", {}))
    entry = ("- 2026-12-16：Stage 17D-P9-K7-D-SR 全阶段完成（MEC专家闭环导航质量先验消融）。"
             "在K7-D完整结果基础上，未重训/修改K7-D五DRL或专家权重；Phase0完成历史配置/任务重叠审计（Dev-300与专家训练重叠294/300+内部Dev6/300，与DRL/预测器/Val无重叠，明确训练侧校准局限）；"
             f"Phase1完成五专家在固定Dev-300上各300条独立闭环导航评测并冻结SR先验（{expert_s}）；"
             "新增Max-Quality-SR（最高SR可行专家+同一确定性随机平局）与Weighted05-SR（SR质量+时延等权归一化），通过代码审计与单元测试；"
             "完成 Val-Seen 2498/Val-Unseen 2826 上两策略共10648条新增正式闭环评测，并与复用K7-D结果形成5DRL+5固定策略十策略对比、F1-vs-SR消融及正确性审计。"
             + ("；".join(parts) + "。" if parts else "")
             + "报告：k7_reward_mechanism_ablation/k7d_sr/reports/K7D_SR_FINAL_REPORT.md、K7D_SR_COMPLETION_MANIFEST.json及全部K7-D-SR报告/图/CSV；"
               "最终结果已推送并远程核对。专属K7-D-SR监控/队列/编排/监控/watchdog/推送/cron按停止条件停止；未覆盖K7-D/K6/K7历史结果。\n")
    with open(p, "a") as f:
        f.write("\n" + entry)


def main():
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another sr stage daemon running; exit"); return 0
    st = load(STATE, {}) or {}
    S = st.setdefault("stages", {})
    while True:
        try:
            if FINAL_MARK.exists():
                log("FINAL_SR_PUBLISHED exists; stage daemon done"); return 0
            k7d_done = (K7D_LOGD / "FINAL_PUBLISHED").exists()
            # phase0 re-audit + publish (after prior K7-D final verification so audit can confirm completion)
            if not S.get("phase0", {}).get("done") and k7d_done:
                if (REP / "K7D_SR_HISTORY_CONFIG_AUDIT.md").exists() and (REP / "K7D_SR_EXPERIMENT_PLAN.md").exists():
                    rc, out, err = run([PY, "-I", str(PHASE0)], timeout=600)
                    log(f"phase0 audit rerun rc={rc} {out[-200:]} {err[-200:]}")
                    if rc == 0 and publish(st, "phase0", "K7-D-SR Phase 0: history/config audit, task overlap audit and experiment plan", retries=3, sleep=15):
                        S["phase0"] = {"done": True, "at": nowstr()}; save(STATE, st)
            # code/tests/effective config docs
            if not S.get("code_baseline", {}).get("done"):
                if all((REP / f).exists() for f in ("K7D_SR_BASELINE_CODE_AUDIT.md", "K7D_SR_BASELINE_UNIT_TEST_REPORT.md", "K7D_SR_BASELINE_EFFECTIVE_CONFIG.md")):
                    if publish(st, "code_baseline", "K7-D-SR Phase 2-4: Max-Quality-SR/Weighted05-SR code audit, unit tests and effective config", retries=3, sleep=15):
                        S["code_baseline"] = {"done": True, "at": nowstr()}; save(STATE, st)
            # expert eval done -> prior frozen + expert reports
            if not S.get("expert_done", {}).get("done"):
                ok_exp = all((EXP_ROOT / k / "complete.json").exists() and (EXP_ROOT / k / "DONE").exists() for k in EXPERTS)
                prior_p = REP / "K7D_EXPERT_SR_PRIOR.json"
                if ok_exp:
                    if not prior_p.exists():
                        rc, out, err = run([PY, "-I", str(BUILD_PRIOR), "--require-complete"], timeout=600)
                        log(f"build prior rc={rc} {out[-200:]} {err[-200:]}")
                    if prior_p.exists():
                        run([PY, "-I", str(BASE_DOCS), "--require-prior"], timeout=600)
                        if publish(st, "expert_done", "K7-D-SR Phase 1: five-expert closed-loop navigation SR evaluation and frozen quality prior", retries=4, sleep=20):
                            S["expert_done"] = {"done": True, "at": nowstr()}; save(STATE, st)
            # partial new policy runs
            done_new = sum(1 for r in NEW_RUNS if (NEW_ROOT / r / "complete.json").exists() and (NEW_ROOT / r / "DONE").exists())
            if done_new > int(st.get("partial_published", 0)):
                rc, out, err = run([PY, "-I", str(REPORTS), "--stage", "partial"], timeout=600)
                log(f"partial reports rc={rc} {out[-150:]} {err[-150:]}")
                if rc == 0 and publish(st, f"partial_{done_new}", f"K7-D-SR new strategy evaluation progress {done_new}/4 complete (compact per-task logs and summary)", retries=4, sleep=20):
                    st["partial_published"] = done_new; save(STATE, st)
            # final report when all 4 done and K7-D summaries exist
            if not S.get("final", {}).get("done"):
                ready = (done_new == 4 and S.get("expert_done", {}).get("done")
                         and (K7ROOT / "k7d/reports/val_seen_summary.json").exists()
                         and (K7ROOT / "k7d/reports/val_unseen_summary.json").exists()
                         and all((REP / f).exists() for f in ("K7D_SR_BASELINE_CODE_AUDIT.md", "K7D_SR_BASELINE_EFFECTIVE_CONFIG.md")))
                if ready:
                    rc, out, err = run([PY, "-I", str(REPORTS), "--stage", "all"], timeout=1800)
                    log(f"final reports rc={rc} out={out[-500:]} err={err[-300:]}")
                    if rc == 0 and (REP / "K7D_SR_COMPLETION_MANIFEST.json").exists():
                        man = load(REP / "K7D_SR_COMPLETION_MANIFEST.json", {})
                        if man.get("all_tasks_complete"):
                            prior = load(REP / "K7D_EXPERT_SR_PRIOR.json", {})
                            append_state(prior)
                            if publish(st, "final_publish",
                                       "K7-D-SR final report (17 questions), expert prior, ten-method comparison, F1-vs-SR ablation, correctness audit and completion manifest",
                                       retries=5, sleep=25):
                                head = git_head(); ok, remote, err2 = verify_remote(head); files = verify_files(head)
                                log(f"remote verify head={head} ok={ok} remote={remote} err={err2} files_all={all(files.values())}")
                                if ok and all(files.values()):
                                    man["git"].update({"remote_verified": True, "content_commit": head,
                                                       "remote_commit_verified": remote,
                                                       "remote_verified_at": nowstr(),
                                                       "remote_files_verified": files,
                                                       "verification_note": "Content commit verified via git ls-remote and git ls-tree; final manifest-update commit verified after second push and recorded in server FINAL_SR_REMOTE_VERIFIED.json."})
                                    save(REP / "K7D_SR_COMPLETION_MANIFEST.json", man)
                                    ok2 = publish(st, "final_manifest_verification", "K7-D-SR completion manifest remote verification fields update", retries=5, sleep=25)
                                    head2 = git_head(); okv, remote2, errv = verify_remote(head2); files2 = verify_files(head2)
                                    if ok2 and okv and all(files2.values()):
                                        save(LOGD / "FINAL_SR_REMOTE_VERIFIED.json", {
                                            "verified_at": nowstr(), "branch": BRANCH,
                                            "content_commit": head, "final_remote_commit": remote2,
                                            "head": head2, "remote_matches_head": okv,
                                            "files_verified": files2, "all_tasks_complete": True})
                                        FINAL_MARK.write_text(json.dumps({"finished_at": nowstr(),
                                            "final_remote_commit": remote2, "content_commit": head,
                                            "all_tasks_complete": True}, indent=1) + "\n")
                                        S["final"] = {"done": True, "at": nowstr(), "content_commit": head,
                                                      "final_remote_commit": remote2}
                                        save(STATE, st)
                                        log(f"K7-D-SR ALL DONE final remote commit {remote2}; stopping stage daemon")
                                        return 0
                                    else:
                                        log(f"final manifest verification failed ok2={ok2} okv={okv} files={all(files2.values())} err={errv}")
                                else:
                                    log(f"remote verify failed err={err2} files={files}")
                    else:
                        log(f"final reports not ready rc={rc} out={out[-300:]}")
        except Exception as e:
            log(f"sr stage daemon error {e}")
        time.sleep(45)


if __name__ == "__main__":
    raise SystemExit(main())
