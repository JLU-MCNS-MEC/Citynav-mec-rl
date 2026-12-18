#!/usr/bin/env python3
"""P9-K9-C trainer: direct success-gated average single-step service latency optimization.

Reward (K9-C):
  R_i = S_i * (1 - c_i) = S_i * (1 - D_i/(400*T_i)); failure R_i = 0.
  c_0 = 0; c_t = C_t / (t*400); r_latency,t = -(c_t - c_{t-1});
  success terminal +1 once; failure terminal compensation +c_T once.
  Success sum = 1 - c_T; failure sum = 0.
  No fixed SR bonus, no historical SR denominator, no cumulative-latency direct target,
  no SR constraint, no dynamic Lagrange multipliers.

Algorithms: DQN / DDPG / SAC only, from Episode 0 random initialization, seed=42,
never loads K9-A/K9-B/historical DRL weights/replay/optimizers. Environment/state(159)/
predictors/experts/network/lr/exploration/gamma=1/task order identical to K9-A.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
K9C_ROOT = HERE.parent; K9_ROOT = K9C_ROOT.parent; P9K = K9_ROOT.parent; REPO = K9_ROOT.parents[4]
for p in [HERE, P9K / "scripts"]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import k_common as kc
import train17c as base
from pool17 import load_pool
from train_p6 import epsilon
from updates_p9 import act_p9, make_agents_p9, dqn_update_p9, sac_update_p9
from k9c_common import (K9CReward, K9CReplay, K9CNStep, run_episode_k9c,
                        ref_k9c, ref_k9a, D_REF_MS, CONFIG_NAME)

SCHEDULE = 4000; UPDATE_EVERY = 4
ALGOS = ["dqn", "ddpg", "sac"]
TYPES = kc.TYPES

def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}

def shares(env):
    ex = {k: 0 for k in TYPES}
    for i, v in enumerate(env.model_selection): ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()

def save_ckpt(path, algo, ag, cfg, ep, global_step, updates, perm, ptr, rng, perm_rng,
              replay, hist_sr, state_mode, state_dim, pred_sha):
    d = {"p9": True, "p9k": True, "k9": True, "k9c": True,
         "k8c": False, "k8b": False, "k8a": False,
         "reward_family": "K9-C", "k9_config": CONFIG_NAME, "config_name": CONFIG_NAME,
         "reward_mechanism": "K9-C-direct-success-gated-single-step-latency",
         "beta": 1.0, "d_ref_ms": D_REF_MS, "algorithm": algo, "episode": ep,
         "global_step": global_step, "updates": updates,
         "critic_updates": int(ag.get("critic_updates", 0)),
         "config": cfg, "policy": base.policy_state(algo, ag), "optimizers": base.optimizer_state(algo, ag),
         "state": {"perm": perm.tolist(), "ptr": ptr, "np_rng": rng.bit_generator.state,
                   "perm_rng": perm_rng.bit_generator.state},
         "rng": {"torch": torch.get_rng_state(),
                 "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                 "numpy": np.random.get_state(), "python": random.getstate()},
         "hist_sr": list(hist_sr), "state_mode": state_mode, "state_dim": int(state_dim),
         "predictor_sha": pred_sha, "replay": replay.state_dict()}
    tmp = path.with_name(path.name + ".tmp"); torch.save(d, tmp); os.replace(tmp, path)

def load_ckpt(path, algo, ag):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not (ck.get("k9") and ck.get("k9c")):
        raise SystemExit("K9-C resume requires a K9-C checkpoint (k9=True, k9c=True); historical/K9-A/K9-B checkpoints forbidden")
    if ck.get("k9_config") != CONFIG_NAME or ck.get("config_name") != CONFIG_NAME:
        raise SystemExit(f"K9-C config mismatch: {ck.get('k9_config')}/{ck.get('config_name')}")
    if ck.get("algorithm") != algo: raise SystemExit("checkpoint algorithm mismatch")
    if abs(float(ck.get("d_ref_ms", -1)) - D_REF_MS) > 1e-9: raise SystemExit("d_ref mismatch")
    if abs(float(ck.get("beta", -1)) - 1.0) > 1e-12: raise SystemExit("K9-C beta mismatch")
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            with torch.no_grad(): ag["log_alpha"].copy_(v.to(ag["log_alpha"].device))
        elif k in ag: ag[k].load_state_dict(v)
    for k, v in ck["optimizers"].items():
        if k in ag: ag[k].load_state_dict(v)
    ag["critic_updates"] = int(ck.get("critic_updates", 0))
    return ck

def prepare_history_resume(out, start_ep, starting_fresh):
    hist_p = out / "history.jsonl"
    if starting_fresh:
        if hist_p.exists() and hist_p.stat().st_size > 0:
            raise SystemExit(f"fresh run but {hist_p} exists non-empty; refusing duplicate logs")
        return [], hist_p
    if not hist_p.exists():
        if start_ep == 0: return [], hist_p
        raise SystemExit(f"resume ep={start_ep} but history.jsonl missing")
    rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
    eps = [int(r["episode"]) for r in rows]
    if len(set(eps)) != len(eps): raise SystemExit("duplicate episodes in history before resume")
    if any(e > start_ep for e in eps):
        bak = out / f"history.jsonl.truncated_bak_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copy2(hist_p, bak)
        kept = sorted([r for r in rows if int(r["episode"]) <= start_ep], key=lambda r: int(r["episode"]))
        hist_p.write_text("".join(json.dumps(r) + "\n" for r in kept)); rows = kept
        eps = [int(r["episode"]) for r in rows]
        print(f"[resume] backed up and truncated history to {len(rows)} rows (<= {start_ep})", flush=True)
    if eps != list(range(1, start_ep + 1)):
        raise SystemExit(f"resume history episodes not contiguous 1..{start_ep}: n={len(eps)}")
    return rows, hist_p

def stage_stats(rows, algo):
    def agg(sub):
        if not sub: return None
        n = len(sub); succ = [r for r in sub if r["success"]]; fail = [r for r in sub if not r["success"]]
        ns = len(succ); sr = ns / n if n else 0.0
        D = np.asarray([float(r["d_sum_ms"]) for r in sub], float)
        Ls = np.asarray([float(r["mean_step_latency_ms"]) for r in succ if r.get("mean_step_latency_ms") is not None], float)
        c_s = np.asarray([float(r["c_i"]) for r in succ], float)
        cond = (1.0 - float(np.mean(c_s))) if len(c_s) else None
        return {"n": n, "n_success": ns, "n_failure": len(fail), "sr": sr,
                "actual_reward_mean": float(np.mean([float(r["training_reward"]) for r in sub])),
                "k9c_reference_reward_mean": float(np.mean([float(r["k9c_reference_reward"]) for r in sub])),
                "k9a_reference_reward_mean": float(np.mean([float(r["k9a_reference_reward"]) for r in sub])),
                "success_conditional_latency_reward": cond,
                "d_avg_all_ms": float(D.mean()),
                "success_D_avg_ms": float(np.mean([float(r["d_sum_ms"]) for r in succ])) if succ else None,
                "success_single_step_avg_ms": float(np.mean(Ls)) if len(Ls)==ns and ns else None,
                "success_single_step_pooled_ms": (float(sum(float(r["d_sum_ms"]) for r in succ)/sum(float(r["T_i"]) for r in succ)) if succ and sum(float(r["T_i"]) for r in succ)>0 else None),
                "success_c_avg": float(np.mean(c_s)) if len(c_s) else None,
                "failure_D_avg_ms": float(np.mean([float(r["d_sum_ms"]) for r in fail])) if fail else None,
                "failure_steps_mean": float(np.mean([int(r["steps"]) for r in fail])) if fail else None,
                "success_steps_mean": float(np.mean([int(r["steps"]) for r in succ])) if succ else None}
    n = len(rows)
    return {"episode": n, "config_name": CONFIG_NAME, "algorithm": algo,
            "first500": agg(rows[:500]), "last500": agg(rows[-500:]),
            "last1000": agg(rows[-1000:]), "last100": agg(rows[-100:]),
            "first1000": agg(rows[:1000]), "all_to_date": agg(rows)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=ALGOS, required=True)
    ap.add_argument("--config-name", choices=[CONFIG_NAME], default=CONFIG_NAME)
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--state-mode", choices=["pred"], default="pred")
    ap.add_argument("--pool-version", default="stage14r")
    ap.add_argument("--norm-file", default="/data/citynav_mec/features/normalization_statistics_stage14_retrain.json")
    ap.add_argument("--sac-alpha-init", type=float, default=3e-4)
    ap.add_argument("--sac-alpha-max", type=float, default=1e-3)
    ap.add_argument("--schedule", type=int, default=SCHEDULE)
    ap.add_argument("--tasks-file", default="")
    ap.add_argument("--orders-file", default="")
    ap.add_argument("--warmup", type=int, default=0, help="smoke override only")
    ap.add_argument("--batch", type=int, default=0, help="smoke override only")
    args = ap.parse_args()
    cfg = base.resolve_config({"episodes": args.episodes, "seed": args.seed, "eval_every": 500},
        Path(REPO / "experiments/17_dual_objective_mec_association/stage17c/train_config.json"))
    cfg.update({"sac_alpha_init": args.sac_alpha_init, "sac_alpha_min": 1e-5,
                "sac_alpha_max": args.sac_alpha_max, "sac_eta": 0.5, "sac_auto_alpha": True,
                "target_sync_steps": 200, "update_every": UPDATE_EVERY})
    if args.warmup: cfg["warmup"] = args.warmup
    if args.batch: cfg["batch"] = args.batch
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pool = load_pool(args.pool_version, args.device)
    cfg["_pool"] = {"version": pool.version, "sha256": dict(pool.sha256), "checkpoints": dict(pool.checkpoints)}
    env_cfg = base.load_config(str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json"))
    ddir = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward"
    tasks_path = Path(args.tasks_file) if args.tasks_file else ddir / "configs/train1000_tasks.json"
    orders_path = Path(args.orders_file) if args.orders_file else ddir / "configs/round_orders.json"
    train_tasks = json.load(open(tasks_path)); orders = json.load(open(orders_path))["orders"]
    round_size = len(orders[0]); assert len(train_tasks) == round_size
    tasks_sha = hashlib.sha256(tasks_path.read_bytes()).hexdigest(); orders_sha = hashlib.sha256(orders_path.read_bytes()).hexdigest()
    state_dim = 159
    ctx = kc.PredictorCtx(args.device, pool)
    env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models, load_norm_file(args.norm_file), env_cfg,
                   flops_map=pool.flops, state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ag = make_agents_p9(args.algorithm, args.device, cfg, state_dim)
    reward = K9CReward(D_REF_MS, window=100, prior=20.0)
    replay = K9CReplay(state_dim, base.N_ACT, int(cfg["replay_cap"]), args.seed, d_ref=D_REF_MS, beta=1.0)
    nstep = K9CNStep(5, replay) if args.algorithm == "dqn" else None
    rng = np.random.default_rng(args.seed); perm_rng = np.random.default_rng(args.seed)
    perm = np.zeros(round_size, dtype=np.int64); ptr = 0; global_step = 0; start_ep = 0; updates = 0
    pred_sha = dict(ctx.sha)
    formula = ("K9-C direct success-gated average single-step latency reward: R_i=S_i*(1-c_i)=S_i*(1-D_i/(T_i*400)); "
               "c_0=0; c_t=C_t/(t*400); r_latency,t=-(c_t-c_{t-1}); success terminal +1 once; failure terminal +c_T once; "
               "gamma=1; failure total strictly 0; no fixed success bonus, no SR constraint, no dynamic lambda/rho, "
               "no historical SR denominator, no cumulative latency as direct reward target")
    p9k_cfg = {"base_reward": "K9-C direct success-gated average single-step service latency reward",
               "mechanism": "K9-C-direct-success-gated-single-step-latency", "reward_family": "K9-C",
               "config_name": CONFIG_NAME, "beta": 1.0, "d_ref_ms": D_REF_MS,
               "reward_formula": formula,
               "unified_reference_C": "R_ref_C=S_i*(1-c_i) (equals actual training reward)",
               "unified_reference_A": "R_ref_A=S_i*(1-0.7*c_i) (evaluation comparison only)",
               "conditional_success_latency_reward": "1-c_i=1-L_i/400 (successful tasks only)",
               "gamma": 1.0, "sr_constraint": "none (50% line is evaluation reference only, not training constraint)",
               "constraints": "none; historical SR kept only as 159-d state channel",
               "schedule": args.schedule, "state_mode": args.state_mode, "state_dim": state_dim,
               "predictor_sha": pred_sha, "extra_uav_ms": kc.EXTRA_UAV_MS, "extra_energy_j": kc.EXTRA_ENERGY_J}
    cfg["p9k"] = p9k_cfg
    cfg["p9d"] = {"state_dim": state_dim, "train_tasks": len(train_tasks), "rounds": len(orders), "round_size": round_size,
                  "tasks_file": str(tasks_path), "orders_file": str(orders_path),
                  "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    if args.resume:
        ck = load_ckpt(args.resume, args.algorithm, ag)
        if ck.get("state_mode") != args.state_mode or int(ck.get("state_dim", 0)) != state_dim: raise SystemExit("state_mode/dim mismatch")
        if ck.get("predictor_sha") and pred_sha and ck["predictor_sha"] != pred_sha: raise SystemExit("predictor SHA mismatch")
        if ck.get("config", {}).get("seed") != args.seed: raise SystemExit("seed mismatch")
        if ck.get("config", {}).get("p9d", {}).get("tasks_sha256") not in (None, tasks_sha): raise SystemExit("tasks SHA mismatch")
        if ck.get("config", {}).get("p9d", {}).get("orders_sha256") not in (None, orders_sha): raise SystemExit("orders SHA mismatch")
        st = ck["state"]; perm = np.asarray(st["perm"], np.int64); ptr = int(st["ptr"])
        rng.bit_generator.state = st["np_rng"]; perm_rng.bit_generator.state = st["perm_rng"]
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"].get("cuda"): torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["python"])
        global_step = int(ck.get("global_step", 0)); start_ep = int(ck.get("episode", 0)); updates = int(ck.get("updates", 0))
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr", []))
        replay.load_state_dict(ck["replay"])
        print(f"[resume] config={CONFIG_NAME} algo={args.algorithm} ep={start_ep} step={global_step} updates={updates}", flush=True)
    else:
        if any(out.iterdir()): raise SystemExit(f"fresh run requires empty out dir; {out} non-empty")
    rows_prev, hist_p = prepare_history_resume(out, start_ep, args.resume == "")
    (out / "effective_config.json").write_text(json.dumps({
        "algorithm": args.algorithm, "config_name": CONFIG_NAME, "state_mode": args.state_mode,
        "mechanism": p9k_cfg["mechanism"], "reward_family": "K9-C", "reward_formula": formula,
        "beta": 1.0, "d_ref_ms": D_REF_MS,
        "state_dim": state_dim, "episodes": args.episodes, "schedule": args.schedule,
        "train_tasks": len(train_tasks), "rounds": len(orders), "round_size": round_size, "seed": args.seed,
        "tasks_file": str(tasks_path), "orders_file": str(orders_path),
        "tasks_sha256": tasks_sha, "orders_sha256": orders_sha, "predictor_sha": pred_sha,
        "extra_uav_ms": kc.EXTRA_UAV_MS, "extra_energy_j": kc.EXTRA_ENERGY_J,
        "env_d_max_ms": env_cfg.d_max_ms, "config": cfg}, indent=2, default=str))
    hist = hist_p.open("a")
    max_identity_err = 0.0; max_step_identity_err = 0.0; negative_success_count = 0
    for ep in range(start_ep + 1, args.episodes + 1):
        frac = min((ep - 1) / (args.schedule - 1), 1.0)
        lo = 1e-4 if args.algorithm == "dqn" else 3e-4; hi = 3e-5 if args.algorithm == "dqn" else 1e-4
        for key, opt in ag.items():
            if key.startswith("opt") and key != "opt_alpha":
                for g in opt.param_groups: g["lr"] = lo + (hi - lo) * frac
        round_cycle = (ep - 1) // round_size; round_idx = round_cycle % len(orders); round_pos = (ep - 1) % round_size
        task = train_tasks[int(orders[round_idx][round_pos])]; ptr = round_pos + 1
        env.start(task); sr_base = reward.begin_episode(); sr_est_start = float(reward.sr_est)
        percept = env.perceive(); s, meta = kc.build_state(env, env_cfg, reward, percept, ctx, "pred")
        if s.shape[0] != 159: raise RuntimeError(f"expected 159-d state, got {s.shape}")
        env.prepare(percept)
        def _agent_fn(s_cur, meta_cur):
            return act_p9(args.algorithm, ag, s_cur, meta_cur["feasible_mec_mask"], args.device, rng, ep, explore=True)
        def _next_state(env_, percept_):
            return kc.build_state(env_, env_cfg, reward, percept_, ctx, "pred")
        ep_t0 = time.time(); last = {}
        def _on_transition():
            nonlocal global_step, updates, last
            global_step += 1
            if replay.size >= int(cfg["warmup"]) and global_step % UPDATE_EVERY == 0:
                if args.algorithm == "dqn": last = dqn_update_p9(ag, replay, args.device, 1.0, cfg)
                elif args.algorithm == "sac": last = sac_update_p9(ag, replay, args.device, 1.0, cfg)
                else: last = base.update_offpolicy(args.algorithm, ag, replay, args.device, 1.0, global_step, cfg)
                updates += 1
            if last and any(isinstance(v, (int, float)) and not math.isfinite(float(v)) for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps({"episode": ep, "step": global_step, "metrics": last}, indent=2))
                raise SystemExit("non-finite update; diagnostic saved")
        stats = run_episode_k9c(env, reward, args.algorithm, s, meta, percept, _agent_fn, _next_state,
                                on_transition=_on_transition, nstep=nstep, replay=replay)
        ep_elapsed = time.time() - ep_t0
        if args.algorithm == "dqn":
            if len(nstep.buf) > 0: raise RuntimeError("n-step buffer not empty after episode terminal")
        ep_r = stats["ep_r"]; r_lat_sum = stats["r_lat_sum"]; st_sum = stats["success_terminal_reward_sum"]
        fc_sum = stats["failure_terminal_compensation_sum"]; tc_sum = stats["terminal_compensation_sum"]
        D_now = float(env.cumulative_coll_latency_ms); T_now = int(env.completed_inference_count)
        success_now = bool(env.success); failure_now = env.failure
        c_now = (D_now / (T_now * D_REF_MS)) if T_now > 0 else 0.0
        L_now = (D_now / T_now) if T_now > 0 else None
        if T_now != stats["n_service_events"]:
            raise SystemExit(f"effective MEC service count mismatch ep={ep}: env={T_now} events={stats['n_service_events']}")
        if T_now != stats["n_transitions"] - (0 if not stats["no_feasible_initial"] else 0):
            raise SystemExit(f"transition/service count mismatch ep={ep}: T={T_now} trans={stats['n_transitions']}")
        comp = reward.components(D_now, T_now, success_now)
        expected = comp["training_reward"]
        ref_c_val = ref_k9c(success_now, D_now, T_now)
        ref_a_val = ref_k9a(success_now, D_now, T_now)
        if abs(ref_c_val - comp["k9c_reference_reward"]) > 1e-12 or abs(expected - ref_c_val) > 1e-12:
            raise SystemExit("K9-C reference formula mismatch")
        if abs(ref_a_val - comp["k9a_reference_reward"]) > 1e-12:
            raise SystemExit("K9-A reference formula mismatch")
        if abs(ep_r - expected) > 1e-6:
            raise SystemExit(f"K9-C episode reward identity mismatch ep={ep}: {ep_r} vs {expected} (diff {ep_r-expected})")
        if abs((r_lat_sum + st_sum + fc_sum) - ep_r) > 1e-8:
            raise SystemExit(f"K9-C step-sum identity mismatch ep={ep}: {r_lat_sum}+{st_sum}+{fc_sum} vs {ep_r}")
        if stats["terminal_events"] != 1:
            raise SystemExit(f"K9-C terminal events !=1 ep={ep}: {stats['terminal_events']}")
        if abs(st_sum - comp["success_terminal_reward"]) > 1e-8 or abs(fc_sum - comp["failure_terminal_compensation"]) > 1e-8:
            raise SystemExit(f"K9-C terminal comp mismatch ep={ep}: {st_sum}/{fc_sum} vs {comp['success_terminal_reward']}/{comp['failure_terminal_compensation']}")
        if abs(r_lat_sum - comp["step_latency_feedback_sum"]) > 1e-8:
            raise SystemExit(f"K9-C latency feedback sum mismatch ep={ep}: {r_lat_sum} vs {comp['step_latency_feedback_sum']}")
        if (not success_now) and abs(ep_r) > 1e-10:
            raise SystemExit(f"K9-C failure training reward not zero ep={ep}: {ep_r}")
        if stats["n_transitions"] > 0:
            buf_ok = abs(stats["buffered_reward_sum"] - ep_r) < 1e-6
        else:
            buf_ok = bool(stats["no_feasible_initial"] and abs(ep_r) < 1e-10)
        if not buf_ok:
            raise SystemExit(f"K9-C buffer reward consistency failed ep={ep}: {stats['buffered_reward_sum']} vs {ep_r}")
        id_err = abs(ep_r - expected); max_identity_err = max(max_identity_err, id_err)
        step_id_err = abs((r_lat_sum + st_sum + fc_sum) - ep_r); max_step_identity_err = max(max_step_identity_err, step_id_err)
        reward.end_episode(success_now)
        sr_m100 = float(np.mean(reward.hist)) if len(reward.hist) else None
        ex, node_list = shares(env)
        task_id = f"{task.get('map','unknown')}:{int(task['index'])}"
        last_stats = {("update_" + k if k == "alpha" else k): v for k, v in last.items()}
        rec = {
            "episode": ep, "task_id": task_id, "task_index": int(task["index"]), "algorithm": args.algorithm,
            "config_name": CONFIG_NAME, "round": int(round_cycle + 1), "order_round": int(round_idx + 1), "round_pos": int(round_pos),
            "success": success_now, "failure": failure_now,
            "termination_reason": env.terminated_reason or failure_now or ("success" if success_now else "unknown"),
            "T_i": int(T_now), "effective_mec_service_count": int(T_now), "service_count": int(T_now),
            "service_attempt_count": int(env.service_attempt_count),
            "nav_steps": int(env.step_idx), "steps": int(env.step_idx),
            "D_i_ms": D_now, "d_sum_ms": D_now, "L_i_ms": L_now, "mean_step_latency_ms": L_now, "c_i": float(c_now),
            "reward": float(ep_r), "reward_actual": float(ep_r), "training_reward": float(ep_r),
            "reward_identity_expected": float(expected), "reward_identity_diff": float(ep_r - expected),
            "reward_identity_abs_err": float(id_err), "step_sum_identity_diff": float(step_id_err),
            "fixed_success_reward": 0.0,
            "success_conditional_latency_reward": comp["success_conditional_latency_reward"],
            "step_latency_feedback_sum": float(r_lat_sum),
            "success_terminal_reward": float(st_sum), "failure_terminal_compensation": float(fc_sum),
            "terminal_compensation": float(tc_sum), "terminal_events": int(stats["terminal_events"]),
            "terminal_compensation_nonzero_count": int(stats["terminal_comp_nonzero_events"]),
            "k9c_reference_reward": float(ref_c_val), "r_ref_c": float(ref_c_val),
            "k9a_reference_reward": float(ref_a_val), "r_ref_a": float(ref_a_val),
            "reference_k9c": float(ref_c_val), "reference_k9a": float(ref_a_val),
            "negative_success_training_reward": bool(success_now and ep_r < 0),
            "sr_m100": sr_m100, "m100_window_len": int(len(reward.hist)),
            "sr_base": float(sr_base), "historical_sr": float(sr_base), "sr_est_start": sr_est_start,
            "sr_window": sr_m100,
            "buffered_reward_sum": float(stats["buffered_reward_sum"]), "n_learning_transitions": int(stats["n_transitions"]),
            "n_buffer_terminal": int(stats["n_buffer_terminal"]), "buffer_reward_matches_log": bool(buf_ok),
            "buffer_reward_consistency": bool(buf_ok), "buffer_reward_diff": float(stats["buffered_reward_sum"] - ep_r),
            "no_feasible_initial": bool(stats["no_feasible_initial"]),
            "no_feasible_after_action": bool(stats["no_feasible_after_action"]),
            "no_feasible_mec_count": int(stats["no_feasible_events"]),
            "energy_j": float(env.cumulative_energy_j),
            "feasible_mean": float(np.mean(stats["feas_counts"])) if stats["feas_counts"] else None,
            "feasible_min": int(min(stats["feas_counts"])) if stats["feas_counts"] else None,
            "coverage_mean": float(np.mean(stats["cov_counts"])) if stats["cov_counts"] else None,
            "latency_regret_mean": float(np.mean(stats["regret"])) if stats["regret"] else None,
            "latency_min_mean": float(np.mean(stats["mins"])) if stats["mins"] else None,
            "expert_selection": ex, "model_selection": node_list,
            "lr": float(next(v for k, v in ag.items() if k.startswith("opt") and k != "opt_alpha").param_groups[0]["lr"]),
            "epsilon": float(epsilon(ep, args.schedule)) if args.algorithm in ("dqn", "ddpg") else None,
            "sac_alpha": float(ag["log_alpha"].detach().exp()) if args.algorithm == "sac" else None,
            "episode_time_sec": float(ep_elapsed), "global_step": int(global_step), "updates": int(updates),
            "state_dim": state_dim, "d_ref_ms": D_REF_MS, "beta": 1.0,
            "reward_mechanism": p9k_cfg["mechanism"], "reward_formula": formula,
            **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in last_stats.items()},
        }
        hist.write(json.dumps(rec) + "\n"); hist.flush()
        if ep % args.save_every == 0 or ep == args.episodes:
            save_ckpt(out / "last.pt", args.algorithm, ag, cfg, ep, global_step, updates, perm, ptr,
                      rng, perm_rng, replay, reward.hist, args.state_mode, state_dim, pred_sha)
            (out / "training_state.json").write_text(json.dumps({
                "config_name": CONFIG_NAME, "algorithm": args.algorithm, "episode": ep,
                "global_step": global_step, "updates": updates,
                "critic_updates": int(ag.get("critic_updates", 0)),
                "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
                "max_reward_identity_diff": float(max_identity_err),
                "max_step_sum_identity_diff": float(max_step_identity_err),
                "negative_success_count": int(negative_success_count)}, indent=2))
            if ep % 500 == 0:
                prev = out / "prev.pt"
                if prev.exists(): prev.unlink()
                shutil.copy2(out / "last.pt", prev)
                shutil.copy2(out / "last.pt", out / f"stage_{ep}.pt")
            if ep % 1000 == 0:
                mdir = out / "checkpoints"; mdir.mkdir(exist_ok=True)
                shutil.copy2(out / "last.pt", mdir / f"milestone_{ep}.pt")
                try:
                    all_rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
                    (out / f"stage_stats_ep{ep}.json").write_text(json.dumps(stage_stats(all_rows, args.algorithm), indent=2) + "\n")
                except Exception as e:
                    print(f"[stage_stats warning] {type(e).__name__}: {e}", flush=True)
    hist.close()
    final_audit = replay.audit()
    (out / "final_buffer_audit.json").write_text(json.dumps(final_audit, indent=2))
    (out / "DONE").write_text("ok\n")
    (out / "training_summary.json").write_text(json.dumps({
        "algorithm": args.algorithm, "config_name": CONFIG_NAME, "episodes": args.episodes,
        "final_episode": args.episodes, "reward_family": "K9-C", "beta": 1.0, "d_ref_ms": D_REF_MS,
        "max_reward_identity_diff": float(max_identity_err),
        "max_step_sum_identity_diff": float(max_step_identity_err),
        "negative_success_training_reward_count": int(negative_success_count),
        "seed": args.seed, "state_dim": state_dim, "n_updates": int(updates),
        "final_buffer_audit": final_audit}, indent=2))
    print(f"DONE {CONFIG_NAME} {args.algorithm} eps={args.episodes} max_identity_diff={max_identity_err}", flush=True)

if __name__ == "__main__":
    main()
