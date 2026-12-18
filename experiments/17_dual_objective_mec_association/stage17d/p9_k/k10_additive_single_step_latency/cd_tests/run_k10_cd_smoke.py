#!/usr/bin/env python3
"""Real-environment 1-episode smoke tests for all six K10-C/D runs + checkpoint-resume equivalence."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; K10 = HERE.parent; CD = K10
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = Path("/data/citynav_mec/logs/p9_k10_cd"); LOGD.mkdir(parents=True, exist_ok=True)
SMOKE_ROOT = Path("/data/citynav_mec/runs/p9_k/k10_cd_smoke")
if SMOKE_ROOT.exists(): shutil.rmtree(SMOKE_ROOT)
SMOKE_ROOT.mkdir(parents=True)
REQ = ["experiment","algorithm","seed","episode","task_id","task_order","success","termination_reason",
       "navigation_steps","completed_inference_count","valid_service_count","no_feasible_mec_count",
       "cumulative_e2e_ms","avg_single_step_latency_ms","communication_latency_ms","inference_latency_ms",
       "latency_regret_mean","actual_episode_reward","formula_episode_reward","sum_step_rewards",
       "reward_identity_error","success_reward_component","latency_reward_component","terminal_reward",
       "alpha","beta","history_sr","latency_denominator_ms","learning_rate","update_count","elapsed_time",
       "r_ref_10A","r_ref_10C","r_ref_10D","r_ref_9A","r_ref_9C","zero_service_task","buffer_reward_matches_log"]
CFG_ALPHA = {"K10-C": (0.2, 0.8), "K10-D": (0.3, 0.7)}
RUNS = [("K10-C","dqn","cuda:0"),("K10-C","ppo","cuda:1"),("K10-C","ddpg","cuda:2"),
        ("K10-D","dqn","cuda:0"),("K10-D","ppo","cuda:1"),("K10-D","ddpg","cuda:2")]

def cmd_for(cfg, algo, out, episodes=1, resume="", save_every=1):
    script = CD / "cd_scripts" / ("train_p9k10_cd_ppo.py" if algo == "ppo" else "train_p9k10_cd_base.py")
    c = [PY, "-I", str(script), "--algorithm", algo, "--config-name", cfg, "--episodes", str(episodes),
         "--seed", "42", "--device", "cuda:0", "--out", str(out), "--save-every", str(save_every),
         "--warmup", "0", "--batch", "0"]
    if resume: c += ["--resume", resume]
    return c

def launch_batch(batch):
    procs = []
    for cfg, algo, dev in batch:
        out = SMOKE_ROOT / f"{cfg}_{algo}"
        c = cmd_for(cfg, algo, out, 1, "", 1)
        c[c.index("--device")+1] = dev
        logp = LOGD / f"smoke_{cfg}_{algo}.log"
        fh = open(logp, "w")
        p = subprocess.Popen(c, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONDONTWRITEBYTECODE":"1", "S17C_THREADS":"4"})
        procs.append((cfg, algo, out, p, fh, logp))
    return procs

t0 = time.time(); results = {}
for batch in [RUNS[:3], RUNS[3:]]:
    procs = launch_batch(batch)
    for cfg, algo, out, p, fh, logp in procs:
        rc = p.wait(); fh.close()
        rid = f"{cfg}-{algo.upper()}"
        hp = out / "history.jsonl"
        rec = json.loads(hp.read_text().splitlines()[-1]) if hp.exists() and hp.read_text().strip() else None
        missing = [k for k in REQ if rec is None or k not in rec]
        audit = json.loads((out/"final_buffer_audit.json").read_text()) if (out/"final_buffer_audit.json").exists() else None
        alpha, beta = CFG_ALPHA[cfg]
        gamma_ok = (rec is not None and abs(rec["alpha"]-alpha)<1e-12 and abs(rec["beta"]-beta)<1e-12 and abs(rec["gamma"]-1.0)<1e-12)
        refs_ok = False
        if rec is not None and rec["T_i"] > 0:
            L = rec["D_i_ms"]/rec["T_i"]; S = 1.0 if rec["success"] else 0.0
            refs_ok = (abs(rec["r_ref_10A"] - (0.1*S+0.9*(1-L/400))) < 1e-9 and abs(rec["r_ref_10C"] - (0.2*S+0.8*(1-L/400))) < 1e-9
                       and abs(rec["r_ref_10D"] - (0.3*S+0.7*(1-L/400))) < 1e-9)
        elif rec is not None:
            refs_ok = all(abs(rec[k])<1e-12 for k in ("r_ref_10A","r_ref_10C","r_ref_10D","r_ref_9A","r_ref_9C"))
        results[rid] = {"rc": rc, "rows": sum(1 for l in hp.read_text().splitlines() if l.strip()) if hp.exists() else 0,
                        "done": (out/"DONE").exists(), "last_pt": (out/"last.pt").exists(),
                        "missing_fields": missing, "final_audit": audit, "alpha_beta_gamma_ok": bool(gamma_ok),
                        "refs_ok": bool(refs_ok), "episode": rec["episode"] if rec else None,
                        "success": rec["success"] if rec else None, "T": rec["T_i"] if rec else None,
                        "actual_reward": rec["actual_episode_reward"] if rec else None,
                        "reward_identity_abs_err": rec["reward_identity_abs_err"] if rec else None,
                        "zero_service_task": rec["zero_service_task"] if rec else None,
                        "log_tail": logp.read_text()[-400:] if logp.exists() else ""}
        print(rid, "rc", rc, "rows", results[rid]["rows"], "done", results[rid]["done"], "audit", audit and audit.get("pass"), "missing", len(missing), flush=True)

# checkpoint-resume equivalence: fresh 2 episodes vs 1 episode + resume to 2 for DQN and PPO (K10-C), using GPU0
resume_results = {}
for algo in ("dqn", "ppo"):
    cfg = "K10-C"; dev = "cuda:0"
    fresh = SMOKE_ROOT / f"resume_fresh_{algo}"; part = SMOKE_ROOT / f"resume_part_{algo}"
    c1 = cmd_for(cfg, algo, fresh, 2, "", 1); c1[c1.index("--device")+1] = dev
    c2 = cmd_for(cfg, algo, part, 1, "", 1); c2[c2.index("--device")+1] = dev
    if algo == "ppo": c2 += ["--skip-final-residual-update"]
    c3 = cmd_for(cfg, algo, part, 2, str(part/"last.pt"), 1); c3[c3.index("--device")+1] = dev
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE":"1", "S17C_THREADS":"4"}
    logs = []
    for tag, c in [("fresh2", c1), ("part1", c2), ("resume2", c3)]:
        lp = LOGD / f"smoke_resume_{algo}_{tag}.log"
        with open(lp, "w") as fh:
            rc = subprocess.call(c, stdout=fh, stderr=subprocess.STDOUT, env=env)
        logs.append((tag, rc, lp))
    def load_rows(d): return [json.loads(l) for l in (d/"history.jsonl").read_text().splitlines() if l.strip()]
    rf, rp = load_rows(fresh), load_rows(part)
    keys = ["episode","task_id","task_index","task_order","success","failure","termination_reason","navigation_steps",
            "completed_inference_count","cumulative_e2e_ms","avg_single_step_latency_ms","actual_episode_reward",
            "formula_episode_reward","sum_step_rewards","history_sr_raw","sr_base","alpha","beta"]
    same = len(rf)==2 and len(rp)==2 and all(abs(float(rf[1].get(k,0))-float(rp[1].get(k,0)))<1e-9 if isinstance(rf[1].get(k,0),(int,float)) else rf[1].get(k)==rp[1].get(k) for k in keys)
    maxdiff = max([abs(float(rf[1].get(k,0))-float(rp[1].get(k,0))) for k in keys if isinstance(rf[1].get(k,0),(int,float))] or [0.0])
    resume_results[algo] = {"fresh_rows": len(rf), "resumed_rows": len(rp), "episode2_identical": bool(same), "max_abs_diff": maxdiff,
                            "logs_rc": [(t,rc) for t,rc,_ in logs]}
    print("RESUME", algo, resume_results[algo], flush=True)

out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "device": "cuda (3 GPUs, one process per GPU per wave)",
       "episodes_per_run": 1, "elapsed_sec": time.time()-t0, "runs": results, "resume_tests": resume_results,
       "all_pass": all(v["rc"]==0 and v["rows"]==1 and v["done"] and v["last_pt"] and not v["missing_fields"] and v["final_audit"] and v["final_audit"].get("pass") and v["alpha_beta_gamma_ok"] and v["refs_ok"] for v in results.values()) and all(v["episode2_identical"] for v in resume_results.values())}
Path(CD/"cd_data/k10_cd_smoke_result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False)+"\n")
print("SMOKE_ALL_PASS" if out["all_pass"] else "SMOKE_FAILED", json.dumps({"all_pass": out["all_pass"], "resume": resume_results}))
sys.exit(0 if out["all_pass"] else 1)
