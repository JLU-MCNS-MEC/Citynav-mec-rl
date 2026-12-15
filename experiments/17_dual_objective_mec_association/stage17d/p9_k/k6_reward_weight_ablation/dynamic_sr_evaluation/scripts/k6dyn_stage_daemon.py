#!/usr/bin/env python3
"""Independent stage daemon: finalize reports/plots, staged git commits & pushes.

Never touches training/eval processes. Waits for milestone artifacts and
executes idempotent finalize + publish steps; state persisted to stages.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K6ROOT = HERE.parents[1]
LOGD = Path("/data/citynav_mec/logs/p9_k6d")
EVAL_LOGD = Path("/data/citynav_mec/logs/p9_k6dyn")
STAGES = LOGD / "stages.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
PUBLISH = HERE / "k6_publish.py"
FINALIZE = HERE / "k6dyn_finalize.py"
TRAIN_ANALYSIS = K6ROOT / "k6d_five_algorithm_training/scripts/k6d_training_analysis.py"
FINAL_REPORT = HERE / "generate_final_report.py"
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k6_reward_weight_ablation/"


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


def save_stages(st):
    tmp = STAGES.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False))
    tmp.replace(STAGES)


def run(cmd, timeout=1200):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "")[-2000:], (r.stderr or "")[-2000:]


def publish(st, key, msg, paths, retries=4, sleep=25):
    cmd = [PY, "-I", str(PUBLISH), "--message", msg, "--retries", str(retries),
           "--sleep", str(sleep)]
    if paths:
        cmd += ["--paths"] + paths
    log(f"publish {key}: {msg}")
    rc, out, err = run(cmd, timeout=1800)
    ok = (rc == 0)
    log(f"publish {key} rc={rc} ok={ok} out={out[-300:]} err={err[-200:]}")
    if ok:
        st.setdefault(key, {})["published_at"] = nowstr()
        st[key]["done"] = True
        save_stages(st)
    return ok


def eval_done(fam, split):
    q = load(EVAL_LOGD / "queue_state.json", {}) or {}
    js = [j for j in q.get("jobs", {}).values()
          if j["family"] == fam and j["split"] == split]
    return len(js) >= 5 and all(j.get("done") for j in js)


def train_counts():
    out = {}
    for alg, p in (("SAC", "/data/citynav_mec/runs/p9_k/k6d_ext/D_sac/history.jsonl"),
                   ("TD3", "/data/citynav_mec/runs/p9_k/k6d_ext/D_td3/history.jsonl"),
                   ("DDPG", "/data/citynav_mec/runs/p9_k/k6d_ext/D_ddpg/history.jsonl"),
                   ("PPO", "/data/citynav_mec/runs/p9_k/k6d_ext/D_ppo/history.jsonl")):
        try:
            out[alg] = sum(1 for x in Path(p).read_text().splitlines() if x.strip())
        except Exception:
            out[alg] = 0
    return out


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    st = load(STAGES, {}) or {}
    st.setdefault("milestone_level", 0)
    while True:
        try:
            paths_hist = [PREFIX + "history_sr_diagnostics",
                          PREFIX + "dynamic_sr_evaluation/scripts/k6dyn_fixed_reuse_audit.py",
                          PREFIX + "dynamic_sr_evaluation/comparison/reports/k6_fixed_strategies_dynamic_rewards.csv",
                          PREFIX + "dynamic_sr_evaluation/comparison/reports/K6_FIXED_STRATEGY_REUSE_AUDIT.md"]
            # stage2 history diagnostics
            if not st.get("stage2_history_diag", {}).get("done"):
                rep = K6ROOT / "history_sr_diagnostics/reports"
                cond = all((rep / f).exists() and (rep / f).stat().st_size > 200 for f in (
                    "K6_HISTORY_SR_STATE_AUDIT.md", "K6_HISTORY_SR_SENSITIVITY_REPORT.md",
                    "K6_HISTORY_SR_CLOSED_LOOP_DIAGNOSTIC.md",
                    "history_sr_action_sensitivity.csv", "history_sr_dev300_comparison.csv")) \
                    and (K6ROOT / "history_sr_diagnostics/plots/history_sr_action_sensitivity.png").exists() \
                    and (K6ROOT / "history_sr_diagnostics/plots/history_sr_dev300_4metrics.png").exists()
                if cond:
                    publish(st, "stage2_history_diag",
                            "K6 history-SR diagnostics: state sensitivity, Dev-300 fixed0.5 vs dynamic, fixed reuse",
                            paths_hist)
            # stage3 training milestones every 1000 min-episodes
            tc = train_counts()
            mn = min(tc.values()) if tc else 0
            lvl = int(st.get("milestone_level", 0))
            if mn >= (lvl + 1) * 1000 and not st.get("stage7_training_final", {}).get("done"):
                run([PY, "-I", str(TRAIN_ANALYSIS), "--quiet"], timeout=600)
                new_lvl = mn // 1000
                if publish(st, f"milestone_{new_lvl*1000}",
                           f"K6-D five-algorithm training milestone: all 4 new runs >= {new_lvl*1000} episodes "
                           f"(counts {tc}); MA100 curves and 500-episode trend reports",
                           [PREFIX + "k6d_five_algorithm_training"], retries=3, sleep=20):
                    st["milestone_level"] = new_lvl
                    save_stages(st)
            # stage4 K6-B selection
            if not st.get("stage4_k6b_selection", {}).get("done"):
                if (EVAL_LOGD / "selected_k6b_dynamic.json").exists() and \
                        (K6ROOT / "dynamic_sr_evaluation/k6b/reports/K6B_DYNAMIC_SR_DEV300_CHECKPOINT_SELECTION.md").exists() and \
                        (K6ROOT / "dynamic_sr_evaluation/k6b/reports/K6B_OLD_VS_NEW_CHECKPOINT_COMPARISON.md").exists():
                    publish(st, "stage4_k6b_selection",
                            "K6-B dynamic-SR Dev-300 checkpoint selection and old-vs-new comparison",
                            [PREFIX + "dynamic_sr_evaluation/k6b",
                             PREFIX + "dynamic_sr_evaluation/k6d", PREFIX + "dynamic_sr_evaluation/scripts"])
            # stage5/6 K6-B val splits
            for split, key in (("val_seen", "stage5_k6b_val_seen"),
                               ("val_unseen", "stage6_k6b_val_unseen")):
                if not st.get(key, {}).get("done") and eval_done("k6b", split):
                    rc, out, err = run([PY, "-I", str(FINALIZE), "--stage", "k6b",
                                        "--split", split], timeout=600)
                    log(f"finalize k6b {split} rc={rc} {out[-200:]} {err[-200:]}")
                    if rc == 0:
                        if split == "val_unseen":
                            rc2, o2, e2 = run([PY, "-I", str(FINALIZE), "--stage",
                                               "old_vs_dynamic"], timeout=600)
                            log(f"finalize old_vs_dynamic rc={rc2} {o2[-200:]} {e2[-200:]}")
                        pl = [PREFIX + "dynamic_sr_evaluation/k6b"]
                        if split == "val_unseen":
                            pl.append(PREFIX + "dynamic_sr_evaluation/comparison")
                        publish(st, key, f"K6-B dynamic-SR {split} full evaluation results, plots"
                                + (" and old-vs-dynamic comparison" if split == "val_unseen" else ""),
                                pl)
            # stage7 training final
            if not st.get("stage7_training_final", {}).get("done") and all(v >= 5000 for v in tc.values()):
                run([PY, "-I", str(TRAIN_ANALYSIS), "--quiet"], timeout=600)
                publish(st, "stage7_training_final",
                        "K6-D five-algorithm training complete: final results, MA100 3-panel and comparison plots",
                        [PREFIX + "k6d_five_algorithm_training"])
            # stage8 K6-D selection + fixed audit
            if not st.get("stage8_k6d_selection", {}).get("done"):
                fa = K6ROOT / "history_sr_diagnostics/data/fixed_strategy_reuse_metrics.json"
                eq_ok = False
                if fa.exists():
                    d = load(fa, {})
                    eq = d.get("equivalence_smoke", {})
                    eq_ok = len(eq) >= 6 and all(v.get("exact_match") for v in eq.values())
                if (EVAL_LOGD / "selected_k6d_dynamic.json").exists() and \
                        (K6ROOT / "dynamic_sr_evaluation/k6d/reports/K6D_DEV300_CHECKPOINT_SELECTION.md").exists() and eq_ok:
                    publish(st, "stage8_k6d_selection",
                            "K6-D dynamic-SR Dev-300 checkpoint selection and fixed-strategy reuse audit",
                            [PREFIX + "dynamic_sr_evaluation/k6d",
                             PREFIX + "dynamic_sr_evaluation/comparison",
                             PREFIX + "history_sr_diagnostics",
                             PREFIX + "dynamic_sr_evaluation/scripts"])
            # stage9 K6-D val splits
            for split, key in (("val_seen", "stage9a_k6d_val_seen"),
                               ("val_unseen", "stage9b_k6d_val_unseen")):
                if not st.get(key, {}).get("done") and eval_done("k6d", split):
                    rc, out, err = run([PY, "-I", str(FINALIZE), "--stage", "k6d",
                                        "--split", split], timeout=600)
                    log(f"finalize k6d {split} rc={rc} {out[-200:]} {err[-200:]}")
                    if rc == 0:
                        publish(st, key, f"K6-D dynamic-SR {split} full evaluation results and plots",
                                [PREFIX + "dynamic_sr_evaluation/k6d",
                                 PREFIX + "dynamic_sr_evaluation/comparison"])
            # stage10 final comparison + report
            if not st.get("stage10_final", {}).get("done"):
                ok_comp = st.get("stage9a_k6d_val_seen", {}).get("done") and \
                    st.get("stage9b_k6d_val_unseen", {}).get("done") and \
                    st.get("stage6_k6b_val_unseen", {}).get("done")
                if ok_comp and FINAL_REPORT.exists():
                    rc, out, err = run([PY, "-I", str(FINALIZE), "--stage", "k6b_k6d"], timeout=600)
                    log(f"finalize k6b_k6d rc={rc} {out[-200:]} {err[-200:]}")
                    if rc == 0:
                        rc2, o2, e2 = run([PY, "-I", str(FINAL_REPORT)], timeout=600)
                        log(f"final report rc={rc2} {o2[-300:]} {e2[-200:]}")
                        if rc2 == 0:
                            if publish(st, "stage10_final",
                                       "K6 dynamic-SR final report, K6-B vs K6-D comparison, manifests and recommendation",
                                       [PREFIX + "dynamic_sr_evaluation", PREFIX + "history_sr_diagnostics",
                                        PREFIX + "k6d_five_algorithm_training", "EXPERIMENT_STATE.md"],
                                       retries=5, sleep=25):
                                (LOGD / "FINAL_PUBLISHED").write_text(nowstr() + "\n")
            if st.get("stage10_final", {}).get("done"):
                log("all stages done")
                return
        except Exception as e:
            log(f"daemon error {e}")
        time.sleep(120)


if __name__ == "__main__":
    main()
