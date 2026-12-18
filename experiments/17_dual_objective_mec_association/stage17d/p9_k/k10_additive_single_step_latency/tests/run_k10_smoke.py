#!/usr/bin/env python3
"""K10 real-env smoke: K10-A/K10-B x DQN/DDPG/SAC, two processes per GPU
(same algorithm reward pair on each GPU), separate output root from formal runs."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; K10 = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"; TRAIN = K10 / "scripts/train_p9k10.py"; DATA = K10 / "data"; DATA.mkdir(exist_ok=True)
CONFIGS = ["K10-A", "K10-B"]; ALGOS = ["dqn", "ddpg", "sac"]

def select_gpus(min_free=28000):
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

def validate_run(cfg, algo, out, episodes):
    hp = out / "history.jsonl"; rows = [json.loads(x) for x in hp.read_text().splitlines() if x.strip()] if hp.exists() else []
    res = {"config": cfg, "algorithm": algo, "episodes": episodes, "out": str(out), "n_rows": len(rows), "done": (out / "DONE").exists()}
    try:
        res["max_identity_err"] = max([abs(float(r.get("reward_consistency_error", 9))) for r in rows], default=None)
        res["max_step_err"] = max([abs(float(r.get("step_sum_identity_diff", 9))) for r in rows], default=None)
        res["buffer_all"] = bool(rows) and all(bool(r.get("buffer_reward_matches_log")) for r in rows)
        res["terminal_all1"] = bool(rows) and all(int(r.get("terminal_events", 0)) == 1 for r in rows)
        res["formula_ok"] = True; res["refs_ok"] = True; res["history_ok"] = True; res["zero_ok"] = True; res["breakdown_ok"] = True; res["expert_ok"] = True
        res["n_zero_service"] = 0
        for r in rows:
            S = bool(r["success"]); T = int(r["valid_service_count"]); D = float(r["cumulative_e2e_ms"])
            L = r.get("avg_single_step_latency_ms")
            if T != int(r["completed_inference_count"]) or T != int(r["T_i"]): res["formula_ok"] = False
            Hclip = float(r["history_sr_clipped"]); Hraw = float(r["history_sr_raw"]); Heff = float(r["history_sr_effective"])
            B_expected = 400.0 if cfg == "K10-A" else 200.0 * (1.0 + Hclip)
            if abs(float(r["latency_denominator_ms"]) - B_expected) > 1e-9: res["formula_ok"] = False
            if abs(Hclip - float(np.clip(Hraw, 0.2, 1.0))) > 1e-12: res["history_ok"] = False
            if abs(Heff - ((1.0 - float(r["lambda_hist"])) + float(r["lambda_hist"]) * Hclip)) > 1e-12: res["history_ok"] = False
            if abs(float(r["alpha"]) - 0.1) > 1e-12 or abs(float(r["beta"]) - 0.9) > 1e-12: res["formula_ok"] = False
            if abs(float(r["lambda_hist"]) - (0.0 if cfg == "K10-A" else 0.5)) > 1e-12: res["formula_ok"] = False
            if T == 0:
                res["n_zero_service"] += 1
                if S or r.get("avg_single_step_latency_ms") is not None or abs(float(r["actual_episode_reward"])) > 1e-12: res["zero_ok"] = False
                exp = 0.0; refA = ref9A = ref9C = 0.0
            else:
                c = D / (T * B_expected); L_exp = D / T
                if L is None or abs(float(L) - L_exp) > 1e-7: res["formula_ok"] = False
                exp = 0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - c)
                refA = 0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L_exp / 400.0)
                ref9A = ((0.3 + 0.7 * (1.0 - L_exp / 400.0)) if S else 0.0)
                ref9C = ((1.0 - L_exp / 400.0) if S else 0.0)
                if abs(float(r["terminal_reward"]) - (0.9 + 0.1 * (1.0 if S else 0.0))) > 1e-8: res["formula_ok"] = False
                if abs(float(r["success_reward_component"]) - 0.1 * (1.0 if S else 0.0)) > 1e-12: res["formula_ok"] = False
                if abs(float(r["latency_reward_component"]) - 0.9 * (1.0 - c)) > 1e-8: res["formula_ok"] = False
                if abs(float(r["formula_episode_reward"]) - exp) > 1e-8 or abs(float(r["actual_episode_reward"]) - exp) > 1e-8: res["formula_ok"] = False
                if abs(float(r["r_ref_A"]) - refA) > 1e-9 or abs(float(r["r_ref_9A"]) - ref9A) > 1e-9 or abs(float(r["r_ref_9C"]) - ref9C) > 1e-9: res["refs_ok"] = False
            rr = float(r["actual_episode_reward"])
            if abs(float(r["sum_step_rewards"]) - rr) > 1e-8: res["formula_ok"] = False
            if abs(float(r["step_latency_feedback_sum"]) + float(r["terminal_reward"]) - rr) > 1e-8: res["formula_ok"] = False
            if T > 0 and abs(float(r["communication_latency_ms"]) + float(r["inference_latency_ms"]) + float(r["uav_compute_latency_ms"]) - D) > 1e-3:
                # info only: breakdown sums may differ if some extra terms; record flag
                res["breakdown_ok"] = False
            exr = r.get("expert_selection_ratio", {})
            if not exr or abs(sum(float(v) for v in exr.values()) - 1.0) > 1e-6: res["expert_ok"] = False
        res["fields_ok"] = bool(rows) and all(all(k in r for k in [
            "experiment","algorithm","seed","episode","task_id","task_order","success","termination_reason",
            "navigation_steps","completed_inference_count","valid_service_count","no_feasible_mec_count",
            "cumulative_e2e_ms","avg_single_step_latency_ms","communication_latency_ms","inference_latency_ms",
            "actual_episode_reward","sum_step_rewards","formula_episode_reward","reward_consistency_error",
            "success_reward_component","latency_reward_component","terminal_reward","history_sr_raw",
            "history_sr_clipped","history_sr_effective","latency_denominator_ms","alpha","beta","lambda_hist",
            "learning_rate","exploration_rate","critic_loss","actor_loss","entropy","temperature","replay_size",
            "update_count","elapsed_time","gpu","expert_selection","expert_selection_ratio","zero_service_task"]) for r in rows)
        fba = out / "final_buffer_audit.json"; res["final_buffer_audit_pass"] = bool(json.loads(fba.read_text()).get("pass")) if fba.exists() else False
        summ = json.loads((out / "training_summary.json").read_text()) if (out / "training_summary.json").exists() else {}
        res["n_updates"] = summ.get("n_updates"); res["zero_service_count_summary"] = summ.get("zero_service_count")
        res["pass"] = bool(res["done"] and res["n_rows"] == episodes and res.get("max_identity_err") is not None
                           and res["max_identity_err"] < 1e-5 and res.get("max_step_err", 9) < 1e-7 and res["buffer_all"]
                           and res["terminal_all1"] and res["formula_ok"] and res["refs_ok"] and res["history_ok"]
                           and res["zero_ok"] and res["expert_ok"] and res["fields_ok"] and res["final_buffer_audit_pass"]
                           and res.get("n_updates", 0) >= 1)
    except Exception as e:
        res["inspect_error"] = f"{type(e).__name__}: {e}"; res["pass"] = False
    return res

def run_one(cfg, algo, episodes, save_every, root, gpu, warmup, batch):
    out = root / cfg / f"D_{algo}"
    logd = root / "logs"; logd.mkdir(parents=True, exist_ok=True); logp = logd / f"{cfg}_{algo}.log"
    cmd = [PY, "-I", str(TRAIN), "--algorithm", algo, "--config-name", cfg, "--episodes", str(episodes),
           "--seed", "42", "--device", f"cuda:{gpu}", "--out", str(out), "--save-every", str(save_every),
           "--warmup", str(warmup), "--batch", str(batch)]
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "2"
    t0 = time.time()
    with logp.open("w") as lf: p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(K10), timeout=1800)
    el = time.time() - t0
    res = validate_run(cfg, algo, out, episodes)
    res.update({"rc": p.returncode, "elapsed_sec": round(el, 2), "log": str(logp), "gpu": gpu})
    res["pass"] = bool(res["pass"] and p.returncode == 0)
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--save-every", type=int, default=10); ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--tag", default=""); args = ap.parse_args()
    stamp = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    gmap = select_gpus(); print("smoke gpu_map", gmap, flush=True)
    root = Path(f"/data/citynav_mec/runs/p9_k/k10_smoke_{stamp}"); root.mkdir(parents=True, exist_ok=True)
    jobs = [(cfg, algo) for algo in ALGOS for cfg in CONFIGS]
    print("smoke root", root, flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_one, cfg, algo, args.episodes, args.save_every, root, gmap[algo], args.warmup, args.batch) for cfg, algo in jobs]
        for f in as_completed(futs):
            r = f.result(); results.append(r)
            print(f"{r['config']}-{r['algorithm']} gpu={r['gpu']} rc={r['rc']} pass={r['pass']} eps={r.get('n_rows')} upd={r.get('n_updates')} zero={r.get('n_zero_service')} t={r['elapsed_sec']}s", flush=True)
    order = {f"{c}-{a}": i for i, (c, a) in enumerate(jobs)}; results.sort(key=lambda r: order[f"{r['config']}-{r['algorithm']}"])
    summ = {"created_at": stamp, "root": str(root), "gpu_map": gmap, "episodes": args.episodes,
            "n_runs": len(results), "n_pass": sum(1 for r in results if r["pass"]),
            "all_pass": all(r["pass"] for r in results), "results": results}
    (DATA / f"k10_smoke_{stamp}.json").write_text(json.dumps(summ, indent=2) + "\n")
    allp = DATA / "k10_smoke_all_results.json"
    existing = json.loads(allp.read_text()) if allp.exists() else []
    existing = [x for x in existing if x.get("created_at") != stamp] + [summ]
    allp.write_text(json.dumps(existing, indent=2) + "\n")
    (DATA / "k10_smoke_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print("K10_SMOKE_SUMMARY", summ["n_pass"], "/", summ["n_runs"], "ALL_PASS", summ["all_pass"], flush=True)
    return 0 if summ["all_pass"] else 1
if __name__ == "__main__":
    raise SystemExit(main())
