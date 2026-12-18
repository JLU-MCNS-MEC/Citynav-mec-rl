#!/usr/bin/env python3
"""K9 real-environment smoke: (K9-A/K9-B) x (DQN/DDPG/SAC) concurrently on
3 GPUs with <=2 processes/GPU (DQN pair GPU0, DDPG pair GPU1, SAC pair GPU2)."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K9 = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"; TRAIN = K9 / "scripts/train_p9k9.py"; DATA = K9 / "data"; DATA.mkdir(exist_ok=True)
ALGOS = ["dqn", "ddpg", "sac"]; GPU = {"dqn": 0, "ddpg": 1, "sac": 2}
def run_one(cfg, algo, episodes, save_every, root):
    out = root / cfg / f"D_{algo}"; out.mkdir(parents=True, exist_ok=False)
    logd = root / "logs"; logd.mkdir(parents=True, exist_ok=True); logp = logd / f"{cfg}_{algo}.log"
    cmd = [PY, "-I", str(TRAIN), "--algorithm", algo, "--config-name", cfg, "--episodes", str(episodes),
           "--seed", "42", "--device", f"cuda:{GPU[algo]}", "--out", str(out), "--save-every", str(save_every),
           "--warmup", "1", "--batch", "8"]
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "2"
    t0 = time.time()
    with logp.open("w") as lf: p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(K9), timeout=1800)
    el = time.time() - t0
    res = {"config": cfg, "algorithm": algo, "episodes": episodes, "rc": p.returncode, "elapsed_sec": round(el, 2), "out": str(out), "log": str(logp)}
    try:
        hp = out / "history.jsonl"; rows = [json.loads(x) for x in hp.read_text().splitlines() if x.strip()] if hp.exists() else []
        res["n_rows"] = len(rows); res["done"] = (out / "DONE").exists()
        res["max_identity_err"] = max([float(r.get("reward_identity_abs_err", 9)) for r in rows], default=None)
        res["max_step_err"] = max([float(r.get("step_sum_identity_diff", 9)) for r in rows], default=None)
        res["buffer_all"] = bool(rows) and all(bool(r.get("buffer_reward_matches_log")) for r in rows)
        res["terminal_all1"] = bool(rows) and all(int(r.get("terminal_events", 0)) == 1 for r in rows)
        res["failure_reward_zero"] = bool(rows) and all(abs(float(r.get("training_reward", 0.0))) < 1e-9 for r in rows if not r.get("success"))
        res["T_ok"] = bool(rows) and all(int(r.get("T_i", -1)) == int(r.get("effective_mec_service_count", -2)) and (int(r.get("T_i", 0)) > 0 if r.get("success") else int(r.get("T_i", 0)) >= 0) for r in rows)
        res["c_i_ok"] = bool(rows) and all(abs(float(r["c_i"]) - (float(r["D_i_ms"]) / (int(r["T_i"])*400.0) if int(r["T_i"]) > 0 else 0.0)) < 1e-9 for r in rows)
        res["ref_ok"] = bool(rows) and all(abs(float(r["k9_reference_reward"]) - ((1.0 - 0.7*float(r["c_i"])) if r.get("success") else 0.0)) < 1e-9 for r in rows)
        res["fields_ok"] = bool(rows) and all(all(k in r for k in ["episode","task_id","algorithm","config_name","success","T_i","nav_steps","D_i_ms","mean_step_latency_ms","reward","sr_subreward","delay_subreward","step_latency_feedback_sum","success_terminal_reward","failure_terminal_compensation","full_lagrangian_reward","k9_reference_reward","failure","no_feasible_mec_count","termination_reason","lr","episode_time_sec","rho_used","lambda_used","sr_m100","constraint_violation","expert_selection","model_selection"]) for r in rows)
        ts = out / "training_summary.json"; summ = json.loads(ts.read_text()) if ts.exists() else {}
        fba = out / "final_buffer_audit.json"; res["final_buffer_audit_pass"] = bool(json.loads(fba.read_text()).get("pass")) if fba.exists() else False
        res["n_updates"] = summ.get("n_updates"); res["rho"] = summ.get("final_rho"); res["lambda"] = summ.get("final_lambda")
        res["n_param_updates"] = summ.get("n_param_updates"); res["neg_success"] = summ.get("negative_success_training_reward_count")
        evp = out / "param_updates.jsonl"; evs = [json.loads(x) for x in evp.read_text().splitlines() if x.strip()] if evp.exists() else []
        res["param_events"] = len(evs); res["param_event_eps"] = [int(e.get("episode")) for e in evs]
        res["param_updates_ok"] = True
        if cfg == "K9-B" and episodes >= 100:
            res["param_updates_ok"] = (len(evs) == episodes // 100 and all(int(r.get("episode", 0)) % 100 != 0 or bool(r.get("param_update_this_episode")) for r in rows) and any(int(r.get("episode", 0)) == 100 and bool(r.get("param_update_this_episode")) for r in rows))
            res["k9b_param_fields_ok"] = all(r.get("rho_used") is not None and r.get("lambda_used") is not None and r.get("sr_m100") is not None and r.get("constraint_violation") is not None for r in rows)
        else:
            res["k9b_param_fields_ok"] = True
        res["last"] = {k: rows[-1].get(k) for k in ("episode","success","T_i","D_i_ms","L_i_ms","c_i","reward","k9_reference_reward","rho_used","lambda_used","sr_m100","constraint_violation")} if rows else None
    except Exception as e:
        res["inspect_error"] = f"{type(e).__name__}: {e}"
    res["pass"] = bool(res.get("rc") == 0 and res.get("done") and res.get("n_rows") == episodes and res.get("max_identity_err") is not None and res["max_identity_err"] < 1e-5 and res.get("max_step_err", 9) < 1e-7 and res.get("buffer_all") and res.get("terminal_all1") and res.get("failure_reward_zero") and res.get("T_ok") and res.get("c_i_ok") and res.get("ref_ok") and res.get("fields_ok") and res.get("n_updates", 0) >= 1 and res.get("final_buffer_audit_pass") and res.get("param_updates_ok") and res.get("k9b_param_fields_ok"))
    return res
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episodes", type=int, default=2); ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--configs", default="K9-A,K9-B"); ap.add_argument("--tag", default=""); args = ap.parse_args()
    cfgs = [c.strip() for c in args.configs.split(",") if c.strip()]
    stamp = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S"); root = Path(f"/data/citynav_mec/runs/p9_k/k9_smoke_{stamp}"); root.mkdir(parents=True, exist_ok=True)
    print("smoke root", root, flush=True)
    jobs = [(c, a) for c in cfgs for a in ALGOS]; results = []
    with ThreadPoolExecutor(max_workers=min(6, len(jobs))) as ex:
        futs = [ex.submit(run_one, c, a, args.episodes, args.save_every if args.save_every else (1 if args.episodes <= 5 else 100), root) for c, a in jobs]
        for f in as_completed(futs):
            r = f.result(); results.append(r); print(f"{r['config']} {r['algorithm']} rc={r['rc']} pass={r['pass']} eps={r.get('n_rows')} upd={r.get('n_updates')} events={r.get('param_events')} t={r['elapsed_sec']}s", flush=True)
    order = {f"{c}-{a}": i for i, (c, a) in enumerate(jobs)}; results.sort(key=lambda r: order[f"{r['config']}-{r['algorithm']}"])
    summ = {"created_at": stamp, "root": str(root), "episodes": args.episodes, "n_runs": len(results), "n_pass": sum(1 for r in results if r["pass"]), "all_pass": all(r["pass"] for r in results), "results": results}
    (DATA / f"k9_smoke_{stamp}.json").write_text(json.dumps(summ, indent=2) + "\n")
    # merge into main summary file (for docs)
    allp = DATA / "k9_smoke_all_results.json"
    existing = json.loads(allp.read_text()) if allp.exists() else []
    existing = [x for x in existing if x.get("created_at") != stamp] + [summ]; allp.write_text(json.dumps(existing, indent=2) + "\n")
    (DATA / "k9_smoke_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print("K9_SMOKE_SUMMARY", summ["n_pass"], "/", summ["n_runs"], "ALL_PASS", summ["all_pass"], flush=True)
    return 0 if summ["all_pass"] else 1
if __name__ == "__main__": raise SystemExit(main())
