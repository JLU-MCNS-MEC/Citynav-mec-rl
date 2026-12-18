#!/usr/bin/env python3
"""K9-C real-environment smoke: DQN/DDPG/SAC concurrently, one permitted GPU per algo."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K9C = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"; TRAIN = K9C / "scripts/train_p9k9c.py"; DATA = K9C / "data"; DATA.mkdir(exist_ok=True)
ALGOS = ["dqn", "ddpg", "sac"]

def select_gpus(min_free=15000):
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout
    gpus = []
    for ln in out.splitlines():
        if not ln.strip(): continue
        i, f = [x.strip() for x in ln.split(",")[:2]]
        if float(f) >= min_free: gpus.append((int(f), int(i)))
    gpus.sort(reverse=True)
    if len(gpus) < 3: raise SystemExit(f"need 3 GPUs with free>={min_free} MiB; got {gpus}")
    return {"dqn": gpus[0][1], "ddpg": gpus[1][1], "sac": gpus[2][1]}

def run_one(algo, episodes, save_every, root, gpu):
    out = root / f"D_{algo}"; out.mkdir(parents=True, exist_ok=False)
    logd = root / "logs"; logd.mkdir(parents=True, exist_ok=True); logp = logd / f"K9-C_{algo}.log"
    cmd = [PY, "-I", str(TRAIN), "--algorithm", algo, "--config-name", "K9-C", "--episodes", str(episodes),
           "--seed", "42", "--device", f"cuda:{gpu}", "--out", str(out), "--save-every", str(save_every)]
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "2"
    t0 = time.time()
    with logp.open("w") as lf: p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(K9C), timeout=1800)
    el = time.time() - t0
    res = {"config": "K9-C", "algorithm": algo, "gpu": gpu, "episodes": episodes, "rc": p.returncode,
           "elapsed_sec": round(el, 2), "out": str(out), "log": str(logp)}
    try:
        hp = out / "history.jsonl"; rows = [json.loads(x) for x in hp.read_text().splitlines() if x.strip()] if hp.exists() else []
        res["n_rows"] = len(rows); res["done"] = (out / "DONE").exists()
        res["max_identity_err"] = max([float(r.get("reward_identity_abs_err", 9)) for r in rows], default=None)
        res["max_step_err"] = max([float(r.get("step_sum_identity_diff", 9)) for r in rows], default=None)
        res["buffer_all"] = bool(rows) and all(bool(r.get("buffer_reward_matches_log")) for r in rows)
        res["terminal_all1"] = bool(rows) and all(int(r.get("terminal_events", 0)) == 1 for r in rows)
        res["failure_reward_zero"] = bool(rows) and all(abs(float(r.get("training_reward", 0.0))) < 1e-9 for r in rows if not r.get("success"))
        res["T_ok"] = bool(rows) and all(int(r.get("T_i", -1)) == int(r.get("effective_mec_service_count", -2)) == int(r.get("service_count", -3)) and (int(r.get("T_i", 0)) > 0 if r.get("success") else int(r.get("T_i", 0)) >= 0) for r in rows)
        res["c_i_ok"] = bool(rows) and all(abs(float(r["c_i"]) - (float(r["D_i_ms"]) / (int(r["T_i"])*400.0) if int(r["T_i"]) > 0 else 0.0)) < 1e-9 for r in rows)
        res["L_i_ok"] = bool(rows) and all((r.get("L_i_ms") is None and int(r["T_i"]) == 0) or (r.get("L_i_ms") is not None and abs(float(r["L_i_ms"]) - float(r["D_i_ms"])/int(r["T_i"])) < 1e-7) for r in rows)
        res["ref_c_ok"] = bool(rows) and all(abs(float(r["k9c_reference_reward"]) - ((1.0-float(r["c_i"])) if r.get("success") else 0.0)) < 1e-9 and abs(float(r["training_reward"]) - float(r["k9c_reference_reward"])) < 1e-7 for r in rows)
        res["ref_a_ok"] = bool(rows) and all(abs(float(r["k9a_reference_reward"]) - ((1.0-0.7*float(r["c_i"])) if r.get("success") else 0.0)) < 1e-9 for r in rows)
        res["conditional_ok"] = bool(rows) and all((r.get("success_conditional_latency_reward") is None and not r.get("success")) or (r.get("success_conditional_latency_reward") is not None and abs(float(r["success_conditional_latency_reward"]) - (1.0-float(r["c_i"]))) < 1e-9) for r in rows)
        res["beta_ok"] = bool(rows) and all(abs(float(r.get("beta", -1)) - 1.0) < 1e-12 for r in rows)
        fields = ["episode","task_id","algorithm","config_name","success","T_i","effective_mec_service_count","nav_steps","steps",
                  "D_i_ms","L_i_ms","mean_step_latency_ms","c_i","reward","training_reward","reward_identity_expected",
                  "reward_identity_abs_err","step_sum_identity_diff","step_latency_feedback_sum","success_terminal_reward",
                  "failure_terminal_compensation","terminal_compensation","terminal_events","k9a_reference_reward",
                  "k9c_reference_reward","r_ref_a","r_ref_c","success_conditional_latency_reward","fixed_success_reward",
                  "failure","termination_reason","no_feasible_mec_count","energy_j","expert_selection","model_selection",
                  "lr","epsilon","episode_time_sec","buffer_reward_matches_log","beta","d_ref_ms"]
        res["fields_ok"] = bool(rows) and all(all(k in r for k in fields) for r in rows)
        ts = out / "training_summary.json"; summ = json.loads(ts.read_text()) if ts.exists() else {}
        fba = out / "final_buffer_audit.json"; res["final_buffer_audit_pass"] = bool(json.loads(fba.read_text()).get("pass")) if fba.exists() else False
        res["n_updates"] = summ.get("n_updates"); res["beta"] = summ.get("beta"); res["d_ref_ms"] = summ.get("d_ref_ms")
        res["neg_success"] = summ.get("negative_success_training_reward_count")
        res["last"] = {k: rows[-1].get(k) for k in ("episode","success","T_i","D_i_ms","L_i_ms","c_i","training_reward","k9c_reference_reward","k9a_reference_reward","success_conditional_latency_reward")} if rows else None
    except Exception as e:
        res["inspect_error"] = f"{type(e).__name__}: {e}"
    res["pass"] = bool(res.get("rc") == 0 and res.get("done") and res.get("n_rows") == episodes
                       and res.get("max_identity_err") is not None and res["max_identity_err"] < 1e-5
                       and res.get("max_step_err", 9) < 1e-7 and res.get("buffer_all") and res.get("terminal_all1")
                       and res.get("failure_reward_zero") and res.get("T_ok") and res.get("c_i_ok") and res.get("L_i_ok")
                       and res.get("ref_c_ok") and res.get("ref_a_ok") and res.get("conditional_ok") and res.get("beta_ok")
                       and res.get("fields_ok") and res.get("n_updates", 0) >= 1 and res.get("final_buffer_audit_pass"))
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episodes", type=int, default=105)
    ap.add_argument("--save-every", type=int, default=100); ap.add_argument("--tag", default=""); args = ap.parse_args()
    stamp = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    gmap = select_gpus(); print("smoke gpu_map", gmap, flush=True)
    root = Path(f"/data/citynav_mec/runs/p9_k/k9c_smoke_{stamp}"); root.mkdir(parents=True, exist_ok=True)
    print("smoke root", root, flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_one, a, args.episodes, args.save_every, root, gmap[a]) for a in ALGOS]
        for f in as_completed(futs):
            r = f.result(); results.append(r)
            print(f"K9-C {r['algorithm']} gpu={r['gpu']} rc={r['rc']} pass={r['pass']} eps={r.get('n_rows')} upd={r.get('n_updates')} t={r['elapsed_sec']}s", flush=True)
    order = {a: i for i, a in enumerate(ALGOS)}; results.sort(key=lambda r: order[r["algorithm"]])
    summ = {"created_at": stamp, "root": str(root), "gpu_map": gmap, "episodes": args.episodes,
            "n_runs": len(results), "n_pass": sum(1 for r in results if r["pass"]),
            "all_pass": all(r["pass"] for r in results), "results": results}
    (DATA / f"k9c_smoke_{stamp}.json").write_text(json.dumps(summ, indent=2) + "\n")
    allp = DATA / "k9c_smoke_all_results.json"
    existing = json.loads(allp.read_text()) if allp.exists() else []
    existing = [x for x in existing if x.get("created_at") != stamp] + [summ]
    allp.write_text(json.dumps(existing, indent=2) + "\n")
    (DATA / "k9c_smoke_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print("K9C_SMOKE_SUMMARY", summ["n_pass"], "/", summ["n_runs"], "ALL_PASS", summ["all_pass"], flush=True)
    return 0 if summ["all_pass"] else 1
if __name__ == "__main__": raise SystemExit(main())
