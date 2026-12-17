#!/usr/bin/env python3
"""End-to-end resume test (K8-C1 SAC and K8-C2 PPO): train 2 episodes, resume
from own last.pt to 4 episodes, verify history contiguity/identity/DONE and
refusal of cross-config resume."""
from __future__ import annotations
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K8C = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
TRAIN = K8C / "scripts/train_p9k8c.py"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
ROOT = Path(f"/data/citynav_mec/runs/p9_k/k8c/resume_e2e_{STAMP}")
CFG = {"K8-C1": (0.3, 0.7), "K8-C2": (0.2, 0.8)}
JOBS = [("K8-C1", "sac", "cuda:0"), ("K8-C2", "ppo", "cuda:1")]
OTHER = {"K8-C1": "K8-C2", "K8-C2": "K8-C1"}

def run(cmd, logp, timeout=600):
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "2"
    with open(logp, "a") as lf:
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(K8C), timeout=timeout)
    return p.returncode

def one(cfg, algo, dev):
    out = ROOT / cfg / f"D_{algo}"; out.mkdir(parents=True, exist_ok=False)
    logdir = ROOT / "logs"; logdir.mkdir(parents=True, exist_ok=True)
    logp = logdir / f"{cfg}_{algo}.log"
    base = [PY, "-I", str(TRAIN), "--algorithm", algo, "--config-name", cfg,
            "--seed", "42", "--device", dev, "--out", str(out), "--save-every", "1",
            "--warmup", "1", "--batch", "8", "--ppo-rollout", "32"]
    rc1 = run(base + ["--episodes", "2"], logp)
    ck = out / "last.pt"
    rc2 = run(base + ["--episodes", "4", "--resume", str(ck)], logp) if rc1 == 0 and ck.exists() else -1
    # cross-config resume must fail
    rc3 = run([PY, "-I", str(TRAIN), "--algorithm", algo, "--config-name", OTHER[cfg],
               "--seed", "42", "--device", dev, "--out", str(ROOT / "cross_refused"),
               "--episodes", "5", "--resume", str(ck), "--warmup", "1", "--batch", "8",
               "--ppo-rollout", "32"], logp) if ck.exists() else -1
    rows = [json.loads(x) for x in (out / "history.jsonl").read_text().splitlines() if x.strip()] if (out / "history.jsonl").exists() else []
    return {"config": cfg, "algo": algo, "rc_train": rc1, "rc_resume": rc2, "rc_cross_expect_fail": rc3,
            "n_rows": len(rows), "episodes": [r["episode"] for r in rows],
            "contiguous_1_4": [r["episode"] for r in rows] == [1, 2, 3, 4],
            "max_id_err": max([r["reward_identity_abs_err"] for r in rows], default=None),
            "all_buffer_ok": all(r["buffer_reward_matches_log"] for r in rows),
            "done": (out / "DONE").exists(), "last_ep_ckpt": 4,
            "out": str(out), "log": str(logp)}

def main():
    with ThreadPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(lambda j: one(*j), JOBS))
    summ = {"created_at": STAMP, "results": res,
            "all_pass": all(r["rc_train"] == 0 and r["rc_resume"] == 0 and r["rc_cross_expect_fail"] != 0
                            and r["contiguous_1_4"] and r["n_rows"] == 4 and r["done"]
                            and (r["max_id_err"] or 9) < 1e-5 and r["all_buffer_ok"] for r in res)}
    (K8C / "data/k8c_resume_e2e_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2), flush=True)
    return 0 if summ["all_pass"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
