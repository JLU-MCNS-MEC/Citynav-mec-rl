#!/usr/bin/env python3
"""Resumable single-run SAC trainer for the selected K6-D/E/F weight."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

LOGD = Path("/data/citynav_mec/logs/p9_k6ext")
OUTROOT = Path("/data/citynav_mec/runs/p9_k/k6_ext_selected")
P9K = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
           "17_dual_objective_mec_association/stage17d/p9_k")
TRAINER = P9K / "k6_reward_weight_ablation/scripts/train_p9k6.py"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
JOBS = LOGD / "eval_jobs.json"
RES = LOGD / "sac_reserve.json"
PREF_GPU = {"D": 0, "E": 1, "F": 2}


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=20).stdout
    except Exception:
        return ""


def free(g):
    out = sh(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
              "-i", str(g)])
    try:
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def logline(msg):
    with open(LOGD / "sac_runner.log", "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


def running(out):
    for line in sh(["ps", "-eo", "pid,args"]).splitlines():
        if "train_p9k6.py" in line and "--algorithm sac" in line and str(out) in line:
            return int(line.split()[0])
    return None


def add_sac_eval_jobs(out):
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    have = {(j["split"], j["method"]) for j in jobs}
    for ep in (4500, 5000):
        method = f"selected_sac_ep{ep}"
        if ("dev300", method) not in have:
            jobs.append({"split": "dev300", "method": method,
                         "algorithm": "sac", "ckpt": str(out / f"stage_{ep}.pt"),
                         "episode": ep, "num_shards": 2})
    JOBS.write_text(json.dumps(jobs, indent=1))


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    while True:
        selp = LOGD / "selected_weight.json"
        if not selp.exists():
            time.sleep(30); continue
        try:
            sel = json.loads(selp.read_text())
        except Exception:
            time.sleep(30); continue
        gsel = sel.get("selected")
        if not gsel:
            (LOGD / "SAC_SKIPPED").write_text(sel.get("reason", "no selection"))
            logline("SAC_SKIPPED " + str(sel.get("reason")))
            return 0
        pref = PREF_GPU.get(gsel, 0)
        if not RES.exists():
            RES.write_text(json.dumps({"gpu": pref, "selected": gsel}))
            logline(f"reserve gpu={pref} for selected SAC {gsel}")
        a, b = sel["weights"][gsel]
        out = OUTROOT / f"{gsel}_sac"
        out.mkdir(parents=True, exist_ok=True)
        log = LOGD / "k6ext_sac.log"
        pid = running(out)
        if pid:
            time.sleep(60); continue
        if (out / "DONE").exists():
            add_sac_eval_jobs(out)
            (LOGD / "SAC_DONE").write_text(gsel)
            RES.unlink(missing_ok=True)
            logline("SAC_DONE")
            return 0
        tail = ""
        try:
            tail = "\n".join(log.read_text().splitlines()[-100:])
        except Exception:
            pass
        if f"DONE sac" in tail and (out / "stage_5000.pt").exists():
            (out / "DONE").touch()
            add_sac_eval_jobs(out)
            (LOGD / "SAC_DONE").write_text(gsel)
            RES.unlink(missing_ok=True)
            logline("SAC_DONE")
            return 0
        # reserved GPU only; wait for it to become free
        g = pref
        if free(g) < 15000:
            time.sleep(60); continue
        args = [PY, "-I", str(TRAINER), "--algorithm", "sac",
                "--state-mode", "pred", "--episodes", "5000",
                "--schedule", "4000", "--mu-eta", "0",
                "--reward-a", str(a), "--reward-b", str(b),
                "--save-every", "100", "--device", f"cuda:{g}",
                "--out", str(out)]
        if (out / "last.pt").exists():
            args += ["--resume", str(out / "last.pt")]
        env = dict(os.environ)
        env["S17C_THREADS"] = "6"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        lf = open(log, "a")
        p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env,
                             start_new_session=True)
        logline(f"start selected sac {gsel} a={a} b={b} gpu={g} pid={p.pid}")
        # wait for it, then loop handles DONE/retry
        while p.poll() is None:
            time.sleep(60)
        logline(f"selected sac exited rc={p.returncode}")
        time.sleep(30)


if __name__ == "__main__":
    main()
