#!/usr/bin/env python3
"""Auto-stage daemon: triggers K11-A/B Dev-300 selections, analysis and staged
Git commits/pushes when milestone conditions are met. Never pushes force; uses
explicit K11 paths only. Final stage7 handled by finalize step."""
from __future__ import annotations
import fcntl, json, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11_common as kc
ROOT = kc.K11_ROOT
LOGD = Path("/data/citynav_mec/logs/p9_k11")
STAGES_P = LOGD / "stages_done.json"
MILESTONES_P = LOGD / "milestones.json"
LOCK = LOGD / "k11_auto_stage.lock"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
ALGOS = ["dqn", "ddpg", "ppo"]
VROOT = {"K11-A": "k11a_sr_replace", "K11-B": "k11b_sr_append"}

def now():
    return kc.now_bjt()

def atomic_json(p, obj):
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(p)

def run(cmd, timeout=1200, cwd=ROOT):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)

def log(msg):
    with open(LOGD / "auto_stage.log", "a") as f:
        f.write(f"{now()} {msg}\n")
    print(f"{now()} {msg}", flush=True)

def commit_stage(tag, msg, paths, stages):
    # local commit via git add explicit paths; publisher-like checks; then push daemon handles network
    repo = kc.REPO
    existing = [str(p) for p in paths if (ROOT / p).exists() or (ROOT / p).is_dir()]
    if not existing:
        log(f"{tag}: no paths to commit")
        return None
    # ensure no pre-existing staged unrelated changes
    st = run(["git", "diff", "--cached", "--name-only"], cwd=repo).stdout.splitlines()
    if any(x.strip() for x in st):
        log(f"{tag}: ABORT pre-existing staged changes {st[:5]}")
        return None
    rels = []
    for p in existing:
        rel = str(Path("experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior") / p)
        full = repo / rel
        if full.exists():
            rels.append(rel)
    # check sizes
    bad = []
    for rel in rels:
        fp = repo / rel
        if fp.is_dir():
            for q in fp.rglob("*"):
                if q.is_file() and (q.stat().st_size > 20_000_000 or q.suffix in (".pt", ".pth")):
                    bad.append(str(q))
        else:
            if fp.stat().st_size > 20_000_000:
                bad.append(rel)
    if bad:
        log(f"{tag}: ABORT large files {bad[:5]}")
        return None
    r = run(["git", "add", "--"] + rels, cwd=repo, timeout=600)
    if r.returncode != 0:
        log(f"{tag}: git add failed {r.stderr[-500:]}")
        return None
    staged = [x for x in run(["git", "diff", "--cached", "--name-only"], cwd=repo).stdout.splitlines() if x.strip()]
    prefix = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/"
    if any(not x.startswith(prefix) for x in staged):
        run(["git", "reset", "--"] + staged, cwd=repo)
        log(f"{tag}: ABORT staged outside K11")
        return None
    if not staged:
        log(f"{tag}: nothing to commit")
        return None
    msg2 = msg + "\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"
    c = run(["git", "commit", "-m", msg2], cwd=repo, timeout=600)
    if c.returncode != 0:
        log(f"{tag}: commit failed {c.stderr[-500:]}")
        return None
    head = run(["git", "rev-parse", "HEAD"], cwd=repo).stdout.strip()
    stages[tag] = {"commit": head, "time": now(), "files": len(staged), "tag": tag}
    atomic_json(STAGES_P, stages)
    log(f"{tag}: COMMITTED {head[:12]} files={len(staged)}")
    return head

def main():
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 3
    stages = {}
    if STAGES_P.exists():
        try: stages = json.loads(STAGES_P.read_text())
        except Exception: stages = {}
    milestones = {}
    if MILESTONES_P.exists():
        try: milestones = json.loads(MILESTONES_P.read_text())
        except Exception: milestones = {}
    while True:
        try:
            if (LOGD / "STOP_AUTO_STAGE").exists():
                break
            # 1) run K11-A/B Dev300 selection as soon as 9 dev jobs ready per variant+algo
            for variant in ["K11-A", "K11-B"]:
                for algo in ALGOS:
                    selp = ROOT / VROOT[variant] / "data" / f"selection_{algo}.json"
                    if selp.exists():
                        continue
                    d = ROOT / VROOT[variant] / "dev300" / algo
                    done = sum(1 for ep in [1000,1500,2000,2500,3000,3500,4000,4500,5000] if (d / f"ep{ep}" / "DONE").exists())
                    if done >= 9:
                        r = run([PY, str(HERE / "k11ab_select.py"), "--variant", variant, "--algorithm", algo], timeout=300)
                        log(f"select {variant}:{algo} rc={r.returncode} out={r.stdout.strip()[-300:]}")
            # 2) stage4 training complete (ordered after stage3)
            if "stage4_training_complete" not in stages and "stage3_k11d_complete" in stages:
                train_done = 0
                train_present_at = {}
                for v in ["K11-A", "K11-B"]:
                    for a in ALGOS:
                        d = kc.SERVER_RUN_ROOT / v / f"D_{a}"
                        if (d / "DONE").exists() and (d / "history.jsonl").exists():
                            n = sum(1 for _ in open(d / "history.jsonl"))
                            if n >= 5000:
                                train_done += 1
                                train_present_at[f"{v}:{a}"] = now()
                if train_done >= 6:
                    log("training all 6 complete -> collect + analysis + training reports")
                    r = run([PY, str(HERE / "k11_collect_training.py")], timeout=1200)
                    log(f"collect rc={r.returncode} {r.stdout.strip()[-200:]} {r.stderr[-200:]}")
                    r = run([PY, str(HERE / "k11_analysis.py")], timeout=1800)
                    log(f"analysis rc={r.returncode} {r.stdout.strip()[-300:]} {r.stderr[-300:]}")
                    r = run([PY, str(HERE / "k11_reports.py"), "--training"], timeout=300)
                    log(f"training_reports rc={r.returncode} {r.stderr[-200:]}")
                    paths = ["K11A_SR_REPLACEMENT_TRAINING_REPORT.md", "K11B_SR_APPEND_TRAINING_REPORT.md",
                             "k11a_sr_replace/training", "k11b_sr_append/training",
                             "data/k11_training_stats.json", "data/k11_training_stats.csv",
                             "data/k11_training_m100_curves.csv", "manifests/K11_TRAINING_ARTIFACT_MANIFEST.json",
                             "data/k11_training_artifact_manifest.json",
                             "scripts/k11_collect_training.py", "scripts/k11_analysis.py", "scripts/k11_reports.py",
                             "scripts/k11_plots.py", "scripts/k11_eval_worker.py", "scripts/k11_ops.py",
                             "scripts/k11_push_daemon.py", "scripts/k11_auto_stage.py",
                             "configs/k11_config.json", "scripts/k11_common.py", "scripts/train_p9k11.py",
                             "tests/test_k11_units.py", "K11_PRETRAIN_STATE_AND_REWARD_AUDIT.md",
                             "data/k11_pretrain_audit.json", "data/k11_expert_overlap_audit.json",
                             "data/k11_reward_trajectory_consistency.csv", "data/k11_state_dimension_table.csv",
                             "data/k11_state_groups.csv"]
                    h = commit_stage("stage4_training_complete",
                                     "K11 stage4: K11-A/K11-B all 6 training runs completed 5000 episodes; training stats/reports/artifact manifest",
                                     paths, stages)
                    if h:
                        milestones["training_all_complete"] = {"time": now(), "commit": h, "per_run": train_present_at}
                        atomic_json(MILESTONES_P, milestones)
            # 3) stage3 K11-D all done
            if "stage3_k11d_complete" not in stages:
                nd = sum(1 for a in [f"{i/10:.1f}" for i in range(11)] if (ROOT / "k11d_weight_sensitivity/dev300" / f"weighted_alpha_{a}" / "DONE").exists())
                nv = sum(1 for a in [f"{i/10:.1f}" for i in range(11)] if (ROOT / "k11d_weight_sensitivity/val_seen" / f"weighted_alpha_{a}" / "DONE").exists())
                if nd >= 11 and nv >= 11:
                    log("K11-D all done -> analysis + k11d report + stage3 commit")
                    r = run([PY, str(HERE / "k11_analysis.py")], timeout=1800)
                    log(f"analysis rc={r.returncode} {r.stderr[-200:]}")
                    r = run([PY, str(HERE / "k11_reports.py"), "--k11d"], timeout=300)
                    log(f"k11d_report rc={r.returncode} {r.stderr[-200:]}")
                    paths = ["K11D_WEIGHT_SENSITIVITY_REPORT.md", "K11_WEIGHT_SENSITIVITY.csv",
                             "k11d_weight_sensitivity", "data/k11d_weight_sensitivity_metrics.json",
                             "data/k11d_boundary_equivalence_audit.json", "scripts/k11d_prepare_reuse.py",
                             "scripts/k11_eval_worker.py", "data/k11_all_metrics.json", "K11_ALL_METRICS.csv",
                             "K11_ALL_METRICS.json", "K11_LCSR_CURVES.csv", "plots/data/fig4_source.csv",
                             "plots/data/fig5_source.csv", "plots/fig4_weight_sensitivity_2x2.png",
                             "plots/fig4_weight_sensitivity_2x2.pdf", "plots/fig5_sr_latency_pareto_scatter.png",
                             "plots/fig5_sr_latency_pareto_scatter.pdf"]
                    h = commit_stage("stage3_k11d_complete",
                                     "K11 stage3: K11-D weighted alpha sensitivity complete Dev-300 + Val-Seen (11 weights), boundary equivalence audit, report/data",
                                     paths, stages)
                    if h:
                        milestones["k11d_all_complete"] = {"time": now(), "commit": h}
                        atomic_json(MILESTONES_P, milestones)
            # 4) stage5 K11-A/B Dev300 selection complete
            if "stage5_dev300_selection" not in stages and "stage4_training_complete" in stages:
                dev_done = 0
                for v in ["K11-A", "K11-B"]:
                    for a in ALGOS:
                        for ep in [1000,1500,2000,2500,3000,3500,4000,4500,5000]:
                            if (ROOT / VROOT[v] / "dev300" / a / f"ep{ep}" / "DONE").exists():
                                dev_done += 1
                sel_done = sum(1 for v in ["K11-A", "K11-B"] for a in ALGOS if (ROOT / VROOT[v] / "data" / f"selection_{a}.json").exists())
                if dev_done >= 54 and sel_done >= 6:
                    log("K11-A/B Dev-300 54 + 6 selections done -> analysis + devsel report + stage5 commit")
                    r = run([PY, str(HERE / "k11_analysis.py")], timeout=1800)
                    log(f"analysis rc={r.returncode} {r.stderr[-200:]}")
                    r = run([PY, str(HERE / "k11_reports.py"), "--devsel"], timeout=300)
                    log(f"devsel_report rc={r.returncode} {r.stderr[-200:]}")
                    paths = ["K11_DEV300_CHECKPOINT_SELECTION.md", "K11_AB_DEV300_CHECKPOINT_SELECTION.csv",
                             "k11a_sr_replace/data", "k11b_sr_append/data",
                             "k11a_sr_replace/dev300", "k11b_sr_append/dev300",
                             "data/k11_ab_dev300_criteria_results.json", "data/k11_all_metrics.json",
                             "K11_ALL_METRICS.csv", "K11_ALL_METRICS.json", "K11_LCSR_CURVES.csv",
                             "plots/data/fig3_source.csv", "plots/fig3_k10a_checkpoint_selection_sensitivity.png",
                             "plots/fig3_k10a_checkpoint_selection_sensitivity.pdf"]
                    h = commit_stage("stage5_dev300_selection",
                                     "K11 stage5: K11-A/K11-B Dev-300 54 candidate checkpoints evaluated, C1 selections and K11-C four-criteria candidate results",
                                     paths, stages)
                    if h:
                        milestones["k11ab_dev300_complete"] = {"time": now(), "commit": h}
                        atomic_json(MILESTONES_P, milestones)
            # 5) stage6 ValSeen full closed loop complete
            if "stage6_val_seen_complete" not in stages and "stage5_dev300_selection" in stages:
                val_done = sum(1 for v in ["K11-A", "K11-B"] for a in ALGOS if (ROOT / VROOT[v] / "val_seen" / a / "DONE").exists())
                k11c_done = (ROOT / "k11c_checkpoint_reselection/val_seen_runs/ddpg_ep3500/DONE").exists()
                if val_done >= 6 and k11c_done:
                    log("K11-A/B Val-Seen 6 + K11-C new Val-Seen done -> analysis + reports + stage6 commit")
                    r = run([PY, str(HERE / "k11_analysis.py")], timeout=1800)
                    log(f"analysis rc={r.returncode} {r.stderr[-200:]}")
                    r = run([PY, str(HERE / "k11_reports.py"), "--k11c", "--valseen", "--pareto"], timeout=300)
                    log(f"reports rc={r.returncode} {r.stderr[-200:]}")
                    paths = ["K11C_CHECKPOINT_RESELECTION_REPORT.md", "K11_VAL_SEEN_CLOSED_LOOP_REPORT.md",
                             "K11_PARETO_AND_LCSR_ANALYSIS.md", "K11_ALL_METRICS.csv", "K11_ALL_METRICS.json",
                             "K11_PAIRED_SUCCESS_ANALYSIS.csv", "K11_LCSR_CURVES.csv",
                             "k11a_sr_replace/val_seen", "k11b_sr_append/val_seen",
                             "k11c_checkpoint_reselection/val_seen_runs",
                             "k11c_checkpoint_reselection/data", "data",
                             "K11_CHECKPOINT_SELECTION.csv"]
                    h = commit_stage("stage6_val_seen_complete",
                                     "K11 stage6: Val-Seen full closed-loop results (K11-A/B 6 selected, K11-C new DDPG3500, K11-D 11 weights), paired common-success analysis, Pareto/LCSR reports",
                                     paths, stages)
                    if h:
                        milestones["val_seen_all_complete"] = {"time": now(), "commit": h}
                        atomic_json(MILESTONES_P, milestones)
            atomic_json(MILESTONES_P, milestones)
        except Exception as e:
            import traceback
            log(f"auto_stage exception {type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}")
        time.sleep(45)

if __name__ == "__main__":
    sys.exit(main())
