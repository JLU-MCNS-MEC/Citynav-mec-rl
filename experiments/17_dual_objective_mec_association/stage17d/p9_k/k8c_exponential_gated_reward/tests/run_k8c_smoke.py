#!/usr/bin/env python3
"""Real-environment smoke tests for all 5 DRL algorithms under both K8-C
weight configs (10 short runs) with <=2 processes per GPU / <=6 concurrent."""
from __future__ import annotations
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K8C = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
TRAIN = K8C / "scripts/train_p9k8c.py"
DATA = K8C / "data"; DATA.mkdir(exist_ok=True)
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
ROOT = Path(f"/data/citynav_mec/runs/p9_k/k8c/smoke_{STAMP}")
CONFIGS = {"K8-C1": (0.3, 0.7), "K8-C2": (0.2, 0.8)}
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
WAVES = [
    [("K8-C1","dqn"),("K8-C2","dqn"),("K8-C1","sac"),("K8-C2","sac"),("K8-C1","td3"),("K8-C2","td3")],
    [("K8-C1","ddpg"),("K8-C2","ddpg"),("K8-C1","ppo"),("K8-C2","ppo")],
]
GPU_MAP = {("K8-C1","dqn"):0,("K8-C2","dqn"):0,("K8-C1","sac"):1,("K8-C2","sac"):1,
           ("K8-C1","td3"):2,("K8-C2","td3"):2,("K8-C1","ddpg"):0,("K8-C2","ddpg"):0,
           ("K8-C1","ppo"):1,("K8-C2","ppo"):2}

def run_one(cfg, algo):
    a, b = CONFIGS[cfg]
    out = ROOT / cfg / f"D_{algo}"
    out.mkdir(parents=True, exist_ok=False)
    logdir = ROOT / "logs"; logdir.mkdir(parents=True, exist_ok=True)
    logp = logdir / f"{cfg}_{algo}.log"
    cmd = [PY, "-I", str(TRAIN), "--algorithm", algo, "--config-name", cfg,
           "--episodes", "3", "--seed", "42", "--device", f"cuda:{GPU_MAP[(cfg,algo)]}",
           "--out", str(out), "--save-every", "1", "--warmup", "1", "--batch", "8",
           "--ppo-rollout", "32"]
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "2"
    t0 = time.time()
    with logp.open("w") as lf:
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(K8C), timeout=600)
    el = time.time() - t0
    res = {"config": cfg, "algorithm": algo, "alpha": a, "beta": b, "rc": p.returncode,
           "elapsed_sec": round(el, 2), "out": str(out), "log": str(logp)}
    try:
        hp = out / "history.jsonl"
        rows = [json.loads(x) for x in hp.read_text().splitlines() if x.strip()] if hp.exists() else []
        res["n_episodes"] = len(rows)
        res["done"] = (out / "DONE").exists()
        res["max_reward_identity_abs_err"] = max([r.get("reward_identity_abs_err", 9) for r in rows], default=None)
        res["all_buffer_consistent"] = all(r.get("buffer_reward_matches_log") for r in rows) if rows else False
        res["all_terminal_events_one"] = all(r.get("terminal_events") == 1 for r in rows) if rows else False
        res["failure_rows_reward_zero"] = all(abs(r["reward"]) < 1e-9 for r in rows if not r["success"])
        res["all_episode_fields_present"] = all(all(k in r for k in [
            "episode","task_id","success","d_sum_ms","steps","service_count","mean_step_latency_ms",
            "reward","sr_subreward","exponential_delay_subreward","cumulative_step_latency_feedback",
            "success_terminal_reward","failure_terminal_compensation","reward_identity_diff",
            "buffer_reward_matches_log","failure","sr_base","expert_selection","lr","episode_time_sec",
            "reference_c1","reference_c2","reference_k8b"]) for r in rows) if rows else False
        res["weight_logged_ok"] = all(abs(r.get("alpha",-1)-a)<1e-12 and abs(r.get("beta",-1)-b)<1e-12 for r in rows) if rows else False
        ts = out / "training_summary.json"
        summ = json.loads(ts.read_text()) if ts.exists() else {}
        res["n_updates"] = summ.get("n_updates")
        fba = out / "final_buffer_audit.json"
        res["final_buffer_audit"] = json.loads(fba.read_text()) if fba.exists() else None
        res["final_residual_update"] = (out / "final_residual_update.json").exists()
        if rows:
            r0 = rows[-1]
            res["last_episode"] = {k: r0.get(k) for k in ("episode","success","failure","steps","d_sum_ms","reward","sr_subreward","exponential_delay_subreward","cumulative_step_latency_feedback","success_terminal_reward","failure_terminal_compensation","reward_identity_abs_err","episode_time_sec")}
    except Exception as e:
        res["inspect_error"] = f"{type(e).__name__}: {e}"
    res["pass"] = bool(
        res.get("rc") == 0 and res.get("done") and res.get("n_episodes") == 3 and
        res.get("max_reward_identity_abs_err") is not None and res["max_reward_identity_abs_err"] < 1e-5 and
        res.get("all_buffer_consistent") and res.get("all_terminal_events_one") and
        res.get("failure_rows_reward_zero") and res.get("all_episode_fields_present") and
        res.get("weight_logged_ok") and
        (res.get("n_updates") or 0) >= 1 and
        (res.get("final_buffer_audit") or {}).get("pass", False) and
        (algo != "ppo" or res.get("final_residual_update")))
    return res

def main():
    print(f"smoke root {ROOT}", flush=True)
    results = []
    for wi, wave in enumerate(WAVES):
        print(f"wave {wi+1}: {wave}", flush=True)
        with ThreadPoolExecutor(max_workers=min(6, len(wave))) as ex:
            futs = [ex.submit(run_one, cfg, algo) for cfg, algo in wave]
            for f in as_completed(futs):
                r = f.result(); results.append(r)
                print(f"{r['config']} {r['algorithm']} rc={r['rc']} pass={r['pass']} eps={r.get('n_episodes')} upd={r.get('n_updates')} t={r['elapsed_sec']}s", flush=True)
    order = {f"{c}-{a}": i for i, (c, a) in enumerate([(c, a) for c in CONFIGS for a in ALGOS])}
    results.sort(key=lambda r: order[f"{r['config']}-{r['algorithm']}"])
    summary = {"created_at": STAMP, "root": str(ROOT), "n_runs": len(results),
               "n_pass": sum(1 for r in results if r["pass"]),
               "all_pass": all(r["pass"] for r in results), "results": results}
    (DATA / "k8c_smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SMOKE_SUMMARY", summary["n_pass"], "/", summary["n_runs"], "ALL_PASS", summary["all_pass"], flush=True)
    return 0 if summary["all_pass"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
