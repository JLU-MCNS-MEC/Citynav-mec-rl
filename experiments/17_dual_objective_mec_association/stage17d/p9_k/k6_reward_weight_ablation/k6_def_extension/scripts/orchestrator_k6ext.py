#!/usr/bin/env python3
"""Dependency orchestrator: weight selection -> SAC; Dev-300 selection -> Val-Seen."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

LOGD = Path("/data/citynav_mec/logs/p9_k6ext")
P9K = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
           "17_dual_objective_mec_association/stage17d/p9_k")
PY = "/home/zhangty/envs/citynav-mec/bin/python"
SEL_WEIGHT = P9K / "k6_reward_weight_ablation/selected_sac_validation/scripts/select_weight.py"
SEL_CKPT = P9K / "k6_reward_weight_ablation/k6b_val_seen_evaluation/scripts/select_k6b_checkpoints.py"
JOBS = LOGD / "eval_jobs.json"


def log(msg):
    with open(LOGD / "orchestrator.log", "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


def all_jobs_complete(prefix=""):
    if not JOBS.exists():
        return False
    jobs = json.loads(JOBS.read_text())
    state = {}
    sp = LOGD / "eval_state.json"
    if sp.exists():
        try:
            state = json.loads(sp.read_text())
        except Exception:
            state = {}
    for j in jobs:
        if prefix and not j["split"].startswith(prefix):
            continue
        if prefix == "dev300" and j["split"] != "dev300":
            continue
        for sh in range(int(j.get("num_shards", 2))):
            key = f"{j['split']}|{j['method']}|{sh}"
            v = state.get(key)
            if not v or not v.get("complete"):
                return False
    return True


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    weight_done = False
    ckpt_done = False
    val_done = False
    while True:
        # 1) D/E/F selection (select_weight.py itself waits for training/dev300)
        if not weight_done and not (LOGD / "selected_weight.json").exists():
            r = subprocess.run([PY, "-I", str(SEL_WEIGHT)],
                               capture_output=True, text=True)
            out = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
            if r.returncode == 0:
                weight_done = True
                log("WEIGHT_SELECTION_DONE " + out[-1])
            elif r.returncode == 2:
                pass
            else:
                log(f"select_weight rc={r.returncode} {out[-1]}")
        elif not weight_done:
            weight_done = True
        # 2) Dev-300 checkpoint selection when all dev300 jobs complete
        if not ckpt_done and not (LOGD / "K6B_SELECTION_DONE").exists():
            if all_jobs_complete("dev300"):
                r = subprocess.run([PY, "-I", str(SEL_CKPT)],
                                   capture_output=True, text=True)
                if r.returncode == 0:
                    ckpt_done = True
                    log("CHECKPOINT_SELECTION_DONE " + (r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""))
                else:
                    log(f"select_ckpt rc={r.returncode} {r.stdout[-200:]} {r.stderr[-200:]}")
        elif not ckpt_done:
            ckpt_done = True
        # 3) Final sentinel when all evals and conditional SAC done
        if (weight_done and ckpt_done
                and (LOGD / "EVAL_ALL_DONE").exists()
                and (LOGD / "SAC_DONE").exists()
                or (weight_done and ckpt_done and (LOGD / "SAC_SKIPPED").exists()
                    and (LOGD / "EVAL_ALL_DONE").exists())):
            # require val_seen jobs exist and complete
            jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
            has_val = any(j["split"] == "val_seen" for j in jobs)
            if has_val and all_jobs_complete(""):
                if not (LOGD / "ALL_PIPELINE_DONE").exists():
                    (LOGD / "ALL_PIPELINE_DONE").touch()
                    log("ALL_PIPELINE_DONE")
                break
        time.sleep(60)


if __name__ == "__main__":
    main()
