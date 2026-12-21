#!/usr/bin/env python3
"""Unified fresh trainer for K10-A-DQN / K11-A-DQN Standard DQN and Dueling DQN.
Strictly inherits historical K10-A/K11-A state, reward, tasks, seed, hyperparams,
Replay/N-step, epsilon/lr schedule; only changes:
  - target update: Standard DQN (max_a Q_target(s',a)) for both new algorithms
  - network: Standard uses original QNet17; Dueling uses DuelingQNet17 (V+A-mean(A))
No Dueling DDQN; historical DDQN is reused separately, never re-trained here.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dqn_common as dc
for p in dc.EXTRA_PATHS:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import dqn_nets as dn
import dqn_updates as du

import k_common as kc
import train17c as base
from pool17 import load_pool
from train_p6 import epsilon
from updates_p9 import act_p9
from k10_common import (K10Reward, K10Replay, K10NStep, run_episode_k10,
                        K10_ALPHA, K10_BETA, ref_k10a, ref_k9a, ref_k9c, D_REF_MS)
import k11_common as k11
from k11_common import (build_state_k11, load_expert_quality_tables, load_pool_k11,
                        make_k11_reward, state_dim_for, EXPERT_ORDER,
                        ENV_CONFIG_PATH, NORM_FILE, TRAIN_TASKS, ROUND_ORDERS, TRAIN_CONFIG)

SCHEDULE = 4000
UPDATE_EVERY = 4
NSTEP = 5


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def shares(env):
    ex = {k: 0 for k in kc.TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()


def num_or_none(x):
    return float(x) if isinstance(x, (int, float, np.floating)) and math.isfinite(float(x)) else None


def _restore_cuda_rng(states, orig_index=None):
    if not torch.cuda.is_available() or not states:
        return
    try:
        torch.zeros(1, device="cuda:0")
        n = torch.cuda.device_count()
        if len(states) <= n:
            torch.cuda.set_rng_state_all(states)
        else:
            idx = 0 if orig_index is None else int(orig_index)
            st = states[min(idx, len(states) - 1)]
            torch.cuda.set_rng_state(st, 0)
    except Exception as e:
        print(f"[cuda-rng warning] {type(e).__name__}: {e}", flush=True)


def serialize_nstep(nstep):
    buf = []
    for item in list(nstep.buf):
        # item: (s,m,a,delay,r_latency,terminal_comp,success_term,terminal,s2,m2,reward,d_cum,n_service)
        buf.append({
            "s": np.asarray(item[0], np.float32), "m": np.asarray(item[1], np.float32), "a": int(item[2]),
            "delay_step_ms": float(item[3]), "r_latency": float(item[4]), "terminal_comp": float(item[5]),
            "success_term": bool(item[6]), "terminal": bool(item[7]),
            "s2": np.asarray(item[8], np.float32), "m2": np.asarray(item[9], np.float32),
            "reward": float(item[10]), "d_cum_ms": float(item[11]), "n_service": int(item[12]),
        })
    return {"n": int(nstep.n), "buf": buf}


def deserialize_nstep(st, nstep):
    if not st: return
    for item in st.get("buf", []):
        nstep.buf.append((item["s"], item["m"], int(item["a"]), float(item["delay_step_ms"]),
                          float(item["r_latency"]), float(item["terminal_comp"]),
                          bool(item["success_term"]), bool(item["terminal"]),
                          item["s2"], item["m2"], float(item["reward"]),
                          float(item["d_cum_ms"]), int(item["n_service"])))


def save_ckpt(path, ag, cfg, episode, global_step, updates, perm, ptr, rng, perm_rng,
              replay, nstep, hist_sr, state_dim, pred_sha, meta, extra):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    d = {
        "p9": True, "p9k": True, "dqn_comparison": True,
        "experiment": meta["experiment"], "experiment_id": meta["experiment_id"],
        "variant": meta["variant"], "config_name": meta["variant"],
        "algorithm": "dqn", "dqn_variant": meta["dqn_variant"],
        "network": ag["network_name"], "target_mode": "standard",
        "dueling_double": False,
        "reward_family": "K10", "reward_mechanism": "K10-A-Fixed-Additive-Single-Step-Latency",
        "alpha": float(K10_ALPHA), "beta": float(K10_BETA), "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0,
        "episode": int(episode), "global_step": int(global_step), "updates": int(updates),
        "critic_updates": int(ag["critic_updates"]),
        "config": cfg,
        "policy": {"q": ag["q"].state_dict(), "qt": ag["qt"].state_dict()},
        "optimizers": {"opt": ag["opt"].state_dict()},
        "state": {"perm": perm.tolist(), "ptr": int(ptr), "np_rng": rng.bit_generator.state,
                  "perm_rng": perm_rng.bit_generator.state},
        "rng": {"torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "numpy": np.random.get_state(), "python": random.getstate()},
        "hist_sr": list(hist_sr), "state_mode": "pred", "state_dim": int(state_dim),
        "predictor_sha": pred_sha,
        "q_meta": meta.get("q_meta"),
        "replay": replay.state_dict(),
        "nstep": serialize_nstep(nstep),
        **extra,
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(d, tmp)
    os.replace(tmp, path)


def load_ckpt(path, ag, meta, state_dim):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if not ck.get("dqn_comparison"):
        raise SystemExit("resume requires dqn_comparison checkpoint")
    if ck.get("variant") != meta["variant"] or ck.get("dqn_variant") != meta["dqn_variant"]:
        raise SystemExit(f"checkpoint variant mismatch {ck.get('variant')}/{ck.get('dqn_variant')} vs {meta['variant']}/{meta['dqn_variant']}")
    if ck.get("algorithm") != "dqn": raise SystemExit("checkpoint algorithm mismatch")
    if int(ck.get("state_dim", -1)) != int(state_dim): raise SystemExit("state_dim mismatch")
    for k in ("q", "qt"):
        ag[k].load_state_dict(ck["policy"][k])
    ag["opt"].load_state_dict(ck["optimizers"]["opt"])
    ag["critic_updates"] = int(ck.get("critic_updates", 0))
    return ck


def prepare_history_resume(out, start_ep, starting_fresh):
    hist_p = Path(out) / "history.jsonl"
    if starting_fresh:
        if hist_p.exists() and hist_p.stat().st_size > 0:
            raise SystemExit(f"fresh run but {hist_p} exists non-empty; refusing duplicate logs")
        return hist_p
    if not hist_p.exists():
        if start_ep == 0: return hist_p
        raise SystemExit(f"resume ep={start_ep} but history.jsonl missing")
    rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
    eps = [int(r["episode"]) for r in rows]
    if len(set(eps)) != len(eps): raise SystemExit("duplicate episodes in history before resume")
    if any(e > start_ep for e in eps):
        bak = hist_p.with_name(f"history.jsonl.truncated_bak_{time.strftime('%Y%m%d_%H%M%S')}")
        shutil.copy2(hist_p, bak)
        kept = sorted([r for r in rows if int(r["episode"]) <= start_ep], key=lambda r: int(r["episode"]))
        hist_p.write_text("".join(json.dumps(r) + "\n" for r in kept))
        rows = kept; eps = [int(r["episode"]) for r in rows]
        print(f"[resume] backed up/truncated history to {len(rows)} rows (<={start_ep})", flush=True)
    if eps != list(range(1, start_ep + 1)):
        raise SystemExit(f"resume history episodes not contiguous 1..{start_ep}: n={len(eps)}")
    return hist_p


def stage_stats(rows, experiment):
    def agg(sub):
        if not sub: return None
        n = len(sub); succ = [r for r in sub if r.get("success")]
        Lsucc = [float(r["L_i_ms"]) for r in succ if r.get("L_i_ms") is not None]
        Lfail = [float(r["L_i_ms"]) for r in sub if (not r.get("success")) and r.get("L_i_ms") is not None]
        return {"n": n, "n_success": len(succ), "sr": len(succ) / n,
                "reward_mean": float(np.mean([float(r["actual_episode_reward"]) for r in sub])),
                "reward_std": float(np.std([float(r["actual_episode_reward"]) for r in sub], ddof=1)) if n > 1 else None,
                "success_single_step_latency_ms": float(np.mean(Lsucc)) if Lsucc else None,
                "success_cumulative_e2e_ms": float(np.mean([float(r["cumulative_e2e_ms"]) for r in succ])) if succ else None,
                "failure_single_step_latency_ms": float(np.mean(Lfail)) if Lfail else None,
                "zero_service_count": int(sum(1 for r in sub if r.get("zero_service_task")))}
    return {"experiment": experiment, "first500": agg(rows[:500]), "last500": agg(rows[-500:]),
            "last1000": agg(rows[-1000:]), "last100": agg(rows[-100:]), "all_to_date": agg(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["K10-A", "K11-A"], required=True)
    ap.add_argument("--dqn-variant", choices=["standard", "dueling"], required=True)
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--schedule", type=int, default=SCHEDULE)
    ap.add_argument("--pool-version", default="stage14r")
    ap.add_argument("--norm-file", default=str(NORM_FILE))
    ap.add_argument("--tasks-file", default="")
    ap.add_argument("--orders-file", default="")
    ap.add_argument("--warmup", type=int, default=0, help="smoke test override only")
    ap.add_argument("--batch", type=int, default=0, help="smoke test override only")
    args = ap.parse_args()
    variant = args.variant
    experiment = f"{variant}-DQN"
    experiment_id = f"{experiment}_{args.dqn_variant}"
    state_dim = 159
    if state_dim != state_dim_for(variant):
        raise SystemExit("state dim mismatch")
    target_mode = "standard"  # both Standard and Dueling use Standard target; DDQN reused only
    cfg = base.resolve_config({"episodes": args.episodes, "seed": args.seed, "eval_every": 500}, TRAIN_CONFIG)
    cfg.update({"sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3,
                "sac_eta": 0.5, "sac_auto_alpha": True, "target_sync_steps": 200,
                "update_every": UPDATE_EVERY})
    if args.warmup: cfg["warmup"] = args.warmup
    if args.batch: cfg["batch"] = args.batch
    # enforce historical DQN hyperparameter identity
    assert int(cfg["hidden"]) == 256 and float(cfg["lr_dqn"]) == 1e-4
    assert float(cfg["gamma"]) == 1.0 and int(cfg["target_sync_steps"]) == 200
    assert int(cfg["update_every"]) == 4
    if not args.warmup: assert int(cfg["warmup"]) == 2000
    if not args.batch: assert int(cfg["batch"]) == 128
    assert int(cfg["replay_cap"]) == 50000 and args.seed == 42
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out)
    if not args.resume:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"fresh run requires empty out dir; {out} non-empty")
    out.mkdir(parents=True, exist_ok=True)
    # Load pool / frozen prior exactly as the corresponding historical trainer
    q_sr = q_f1 = None; qt_tables = None
    if variant == "K10-A":
        pool = load_pool(args.pool_version, args.device)
    else:
        qt_tables = load_expert_quality_tables()
        q_sr = qt_tables["q_sr"]; q_f1 = qt_tables["q_f1"]
        pool = load_pool_k11(args.pool_version, args.device)
        pool_q = np.asarray([pool.quality[k] for k in EXPERT_ORDER], np.float32)
        if not np.allclose(pool_q, q_f1, atol=1e-7, rtol=0):
            raise SystemExit(f"pool quality vs K11 q_f1 mismatch: {pool_q} vs {q_f1}")
        for k in EXPERT_ORDER:
            if getattr(pool, "sha256", {}).get(k) and pool.sha256[k] != qt_tables["expert_checks"][k]["checkpoint_sha256"]:
                raise SystemExit(f"loaded expert SHA mismatch for {k}")
    cfg["_pool"] = {"version": pool.version, "sha256": dict(pool.sha256), "checkpoints": dict(pool.checkpoints)}
    env_cfg = base.load_config(str(ENV_CONFIG_PATH))
    tasks_path = Path(args.tasks_file) if args.tasks_file else TRAIN_TASKS
    orders_path = Path(args.orders_file) if args.orders_file else ROUND_ORDERS
    train_tasks = json.load(open(tasks_path)); orders = json.load(open(orders_path))["orders"]
    round_size = len(orders[0]); assert len(train_tasks) == round_size
    tasks_sha = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    orders_sha = hashlib.sha256(orders_path.read_bytes()).hexdigest()
    ctx = kc.PredictorCtx(args.device, pool)
    env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                   load_norm_file(args.norm_file), env_cfg, flops_map=pool.flops,
                   state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    # Fresh random agent (target network copied from online at init)
    ag = dn.make_agent(args.dqn_variant, args.device, cfg, state_dim)
    reward = make_k11_reward() if variant == "K11-A" else K10Reward(
        "K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS, window=100, prior=20.0)
    replay = K10Replay(state_dim, base.N_ACT, int(cfg["replay_cap"]), args.seed,
                       alpha=K10_ALPHA, beta=K10_BETA, d_ref=D_REF_MS, lambda_hist=0.0)
    nstep = K10NStep(NSTEP, replay)
    rng = np.random.default_rng(args.seed); perm_rng = np.random.default_rng(args.seed)
    perm = np.zeros(round_size, dtype=np.int64); ptr = 0; global_step = 0; start_ep = 0; updates = 0
    pred_sha = dict(ctx.sha)
    q_meta = None
    if variant == "K11-A":
        q_meta = {"order": EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                  "prior_path": qt_tables["prior_path"], "prior_sha256": qt_tables["prior_sha256"]}
    formula = ("K10-A fixed additive single-step latency reward: G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; "
               "zero-service T_i=0 failure -> G_i=0; c_t=C_t/(N_t*400); r_latency,t=-0.9*(c_t-c_{t-1}); "
               "nonterminal r_t=r_latency,t; terminal(T>0) r_t=r_latency,t+0.9+0.1*S_i; gamma=1; unchanged")
    state_mechanism = ("K10-A pool Macro-F1 quality replaces indices 154:159" if variant == "K10-A"
                       else "K11-A frozen expert closed-loop SR replaces Macro-F1 at indices 154:159")
    meta = {"experiment": experiment, "experiment_id": experiment_id, "variant": variant,
            "dqn_variant": args.dqn_variant, "state_dim": state_dim, "predictor_sha": pred_sha,
            "q_meta": q_meta, "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    resumed_wall_base = 0.0
    if args.resume:
        ck = load_ckpt(args.resume, ag, meta, state_dim)
        if ck.get("predictor_sha") and pred_sha and ck["predictor_sha"] != pred_sha:
            raise SystemExit("predictor SHA mismatch")
        if ck.get("config", {}).get("seed") != args.seed: raise SystemExit("seed mismatch")
        if ck.get("config", {}).get("p9d", {}).get("tasks_sha256") not in (None, tasks_sha):
            raise SystemExit("tasks SHA mismatch")
        if ck.get("config", {}).get("p9d", {}).get("orders_sha256") not in (None, orders_sha):
            raise SystemExit("orders SHA mismatch")
        st = ck["state"]; perm = np.asarray(st["perm"], np.int64); ptr = int(st["ptr"])
        rng.bit_generator.state = st["np_rng"]; perm_rng.bit_generator.state = st["perm_rng"]
        torch.set_rng_state(ck["rng"]["torch"])
        _restore_cuda_rng(ck["rng"].get("cuda") or [], os.environ.get("DQN_ORIG_GPU_INDEX"))
        np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["python"])
        global_step = int(ck.get("global_step", 0)); start_ep = int(ck.get("episode", 0)); updates = int(ck.get("updates", 0))
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr", []))
        replay.load_state_dict(ck["replay"])
        deserialize_nstep(ck.get("nstep"), nstep)
        resumed_wall_base = float(ck.get("wall_clock_elapsed", 0.0))
        print(f"[resume] {experiment_id} dqn_variant={args.dqn_variant} ep={start_ep} step={global_step} updates={updates} hist_len={len(reward.hist)}", flush=True)
    hist_p = prepare_history_resume(out, start_ep, args.resume == "")
    # Effective config: historical K10/K11 shape + explicit DQN comparison identity metadata
    eff = {
        "dqn_comparison": True, "experiment": experiment, "experiment_id": experiment_id,
        "variant": variant, "algorithm": "dqn", "dqn_variant": args.dqn_variant,
        "config_name": variant, "network": ag["network_name"], "target_mode": target_mode,
        "dueling_double": False,
        "state_mode": "pred", "state_dim": state_dim, "state_mechanism": state_mechanism,
        "mechanism": "K10-A-Fixed-Additive-Single-Step-Latency", "reward_family": "K10",
        "reward_formula": formula, "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0,
        "denominator_rule": "B_i=400 ms fixed",
        "zero_service_rule": "T_i=0 failure -> G_i=0, L_i=null, c=0; included in SR/mean reward, excluded from avg single-step latency",
        "episodes": args.episodes, "schedule": args.schedule, "seed": args.seed,
        "train_tasks": len(train_tasks), "rounds": len(orders), "round_size": round_size,
        "tasks_file": str(tasks_path), "orders_file": str(orders_path),
        "tasks_sha256": tasks_sha, "orders_sha256": orders_sha, "predictor_sha": pred_sha,
        "extra_uav_ms": kc.EXTRA_UAV_MS, "extra_energy_j": kc.EXTRA_ENERGY_J,
        "env_d_max_ms": env_cfg.d_max_ms,
    }
    cfg["p9d"] = {"state_dim": state_dim, "train_tasks": len(train_tasks), "rounds": len(orders),
                  "round_size": round_size, "tasks_file": str(tasks_path), "orders_file": str(orders_path),
                  "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    if variant == "K11-A":
        eff.update({
            "state_mechanism": state_mechanism,
            "k10_config": "K10-A",
            "expert_sr_prior": {"path": qt_tables["prior_path"], "sha256": qt_tables["prior_sha256"],
                                "frozen": True, "no_val_seen_or_val_unseen_used": True,
                                "values": {k: float(v) for k, v in zip(EXPERT_ORDER, q_sr)}},
            "expert_macro_f1": {k: float(v) for k, v in zip(EXPERT_ORDER, q_f1)},
            "q_meta": q_meta,
            "initialization": "from Episode 0 random initialization; no K10/K11/K11-A/K12/historical weights loaded",
            "save_frequency": {"last_every": args.save_every, "stage_every": 500, "milestone_every": 1000},
        })
    eff["config"] = cfg
    tmp_eff = out / "effective_config.json.tmp"
    tmp_eff.write_text(json.dumps(eff, indent=2, default=str) + "\n")
    os.replace(tmp_eff, out / "effective_config.json")
    # State function matching original trainer exactly
    if variant == "K10-A":
        def state_fn(env_, percept_):
            return kc.build_state(env_, env_cfg, reward, percept_, ctx, "pred")
    else:
        def state_fn(env_, percept_):
            return build_state_k11(env_, env_cfg, reward, percept_, ctx, variant, q_sr, q_f1=q_f1)
    hist = hist_p.open("a")
    max_identity_err = 0.0; max_step_identity_err = 0.0; zero_service_count = 0
    t_run0 = time.time()
    for ep in range(start_ep + 1, args.episodes + 1):
        frac = min((ep - 1) / (args.schedule - 1), 1.0)
        lo = 1e-4; hi = 3e-5
        lr_now = lo + (hi - lo) * frac
        for g in ag["opt"].param_groups: g["lr"] = lr_now
        round_cycle = (ep - 1) // round_size; round_idx = round_cycle % len(orders); round_pos = (ep - 1) % round_size
        order_pos = int(orders[round_idx][round_pos]); task = train_tasks[order_pos]; ptr = round_pos + 1
        env.start(task)
        sr_base = reward.begin_episode()
        hist_raw = float(reward.history_sr_raw); hist_clipped = float(reward.history_sr_clipped)
        hist_eff = float(reward.history_sr_effective); B_i = float(reward.latency_denominator_ms)
        percept = env.perceive()
        s, st_meta = state_fn(env, percept)
        if s.shape[0] != state_dim:
            raise RuntimeError(f"expected 159-d state, got {s.shape}")
        env.prepare(percept)
        def _agent_fn(s_cur, meta_cur):
            return act_p9("dqn", ag, s_cur, meta_cur["feasible_mec_mask"], args.device, rng, ep, explore=True)
        def _next_state(env_, percept_):
            return state_fn(env_, percept_)
        ep_t0 = time.time(); last = {}
        def _on_transition():
            nonlocal global_step, updates, last
            global_step += 1
            if replay.size >= int(cfg["warmup"]) and global_step % UPDATE_EVERY == 0:
                last = du.dqn_update_comparison(ag, replay, args.device, 1.0, cfg,
                                                target_mode=target_mode,
                                                dueling=(args.dqn_variant == "dueling"))
                updates += 1
            if last and any(isinstance(v, (int, float, np.floating)) and not math.isfinite(float(v)) for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps({"episode": ep, "step": global_step, "metrics": {k: str(v) for k, v in last.items()}}, indent=2))
                raise SystemExit("non-finite update; diagnostic saved")
        stats = run_episode_k10(env, reward, "dqn", s, st_meta, percept, _agent_fn, _next_state,
                                on_transition=_on_transition, nstep=nstep, replay=replay)
        ep_elapsed = time.time() - ep_t0
        if len(nstep.buf) > 0:
            raise RuntimeError("n-step buffer not empty after episode terminal")
        ep_r = stats["ep_r"]; r_lat_sum = stats["r_lat_sum"]; term_sum = stats["terminal_reward_sum"]
        D_now = float(env.cumulative_coll_latency_ms); T_now = int(env.completed_inference_count)
        success_now = bool(env.success); failure_now = env.failure
        L_now = (D_now / T_now) if T_now > 0 else None
        c_now = (D_now / (T_now * B_i)) if T_now > 0 else 0.0
        if T_now == 0 and success_now: raise SystemExit("success with T=0 invalid")
        if T_now != stats["n_service_events"]:
            raise SystemExit(f"MEC service count mismatch ep={ep}: env={T_now} events={stats['n_service_events']}")
        if T_now != stats["n_transitions"] - (0 if not stats["no_feasible_initial"] else 0):
            raise SystemExit(f"transition/service count mismatch ep={ep}: T={T_now} trans={stats['n_transitions']}")
        comp = reward.components(D_now, T_now, success_now)
        expected = comp["training_reward"]
        ref_a_val = ref_k10a(success_now, D_now, T_now)
        ref_9a_val = ref_k9a(success_now, D_now, T_now)
        ref_9c_val = ref_k9c(success_now, D_now, T_now)
        if abs(ref_a_val - comp["r_ref_A"]) > 1e-12 or abs(ref_9a_val - comp["r_ref_9A"]) > 1e-12 or abs(ref_9c_val - comp["r_ref_9C"]) > 1e-12:
            raise SystemExit("K10 reference formula mismatch")
        if abs(ep_r - expected) > 1e-6:
            raise SystemExit(f"K10 episode reward identity mismatch ep={ep}: {ep_r} vs {expected} (diff {ep_r-expected})")
        if T_now == 0 and abs(ep_r) > 1e-12:
            raise SystemExit(f"K10 zero-service reward nonzero ep={ep}: {ep_r}")
        if abs((r_lat_sum + term_sum) - ep_r) > 1e-8:
            raise SystemExit(f"K10 step-sum identity mismatch ep={ep}: {r_lat_sum}+{term_sum} vs {ep_r}")
        if stats["terminal_events"] != 1:
            raise SystemExit(f"K10 terminal events !=1 ep={ep}: {stats['terminal_events']}")
        if abs(term_sum - comp["terminal_reward_component"]) > 1e-8:
            raise SystemExit(f"K10 terminal reward mismatch ep={ep}: {term_sum} vs {comp['terminal_reward_component']}")
        if abs(r_lat_sum - comp["step_latency_feedback_sum"]) > 1e-8:
            raise SystemExit(f"K10 latency feedback sum mismatch ep={ep}: {r_lat_sum} vs {comp['step_latency_feedback_sum']}")
        if stats["n_transitions"] > 0:
            buf_ok = abs(stats["buffered_reward_sum"] - ep_r) < 1e-6
        else:
            buf_ok = bool(stats["no_feasible_initial"] and abs(ep_r) < 1e-10)
        if not buf_ok:
            raise SystemExit(f"K10 buffer reward consistency failed ep={ep}: {stats['buffered_reward_sum']} vs {ep_r}")
        id_err = abs(ep_r - expected); max_identity_err = max(max_identity_err, id_err)
        step_id_err = abs((r_lat_sum + term_sum) - ep_r); max_step_identity_err = max(max_step_identity_err, step_id_err)
        recs = list(getattr(env, "step_records", []) or [])
        sum_d_coll = sum(float(x.get("d_coll_ms", 0.0)) for x in recs)
        comm_ms = sum(float(x.get("d_up_ms", 0.0)) + float(x.get("d_down_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        inf_ms = sum(float(x.get("d_inf_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        uav_ms = sum(float(x.get("d_uav_total_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        if T_now > 0 and abs(sum_d_coll - D_now) > 1e-4:
            raise SystemExit(f"latency breakdown mismatch ep={ep}: sum_records={sum_d_coll} env={D_now}")
        if T_now == 0: zero_service_count += 1
        reward.end_episode(success_now)
        sr_m100 = float(np.mean(reward.hist)) if len(reward.hist) else None
        ex, node_list = shares(env); tot_ex = sum(ex.values()) or 1; ex_ratio = {k: (v / tot_ex) for k, v in ex.items()}
        tot_steps = max(1, sum(node_list)); mec_ratio = {f"mec_{i}": (float(node_list[i]) / tot_steps) for i in range(10)}
        task_id = f"{task.get('map','unknown')}:{int(task['index'])}"
        last_stats = {("update_" + k if k == "alpha" else k): v for k, v in last.items()}
        critic_loss = last.get("loss_q") if last else None
        eps_now = float(epsilon(ep, args.schedule))
        wall_clock = resumed_wall_base + (time.time() - t_run0)
        rec = {
            "experiment": experiment, "experiment_id": experiment_id, "variant": variant,
            "algorithm": "dqn", "dqn_variant": args.dqn_variant, "config_name": variant,
            "seed": args.seed, "episode": ep, "task_id": task_id, "task_index": int(task["index"]),
            "task_order": order_pos, "round": int(round_cycle + 1), "order_round": int(round_idx + 1),
            "round_pos": int(round_pos),
            "success": success_now, "failure": failure_now,
            "termination_reason": env.terminated_reason or failure_now or ("success" if success_now else "unknown"),
            "navigation_steps": int(env.step_idx), "nav_steps": int(env.step_idx), "steps": int(env.step_idx),
            "valid_service_steps": int(T_now), "completed_inference_count": int(T_now),
            "valid_service_count": int(T_now), "T_i": int(T_now),
            "effective_mec_service_count": int(T_now), "service_count": int(T_now),
            "service_attempt_count": int(env.service_attempt_count),
            "no_feasible_mec_count": int(stats["no_feasible_events"]),
            "no_feasible_initial": bool(stats["no_feasible_initial"]),
            "no_feasible_after_action": bool(stats["no_feasible_after_action"]),
            "cumulative_e2e_ms": float(D_now), "D_i_ms": float(D_now), "d_sum_ms": float(D_now),
            "avg_single_step_latency_ms": L_now, "L_i_ms": L_now, "mean_step_latency_ms": L_now,
            "success_single_step_latency_ms": float(L_now) if success_now and L_now is not None else None,
            "success_cumulative_e2e_ms": float(D_now) if success_now else None,
            "c_i": float(c_now),
            "communication_latency_ms": float(comm_ms), "inference_latency_ms": float(inf_ms),
            "uav_compute_latency_ms": float(uav_ms),
            "actual_episode_reward": float(ep_r), "reward": float(ep_r), "training_reward": float(ep_r),
            "sum_step_rewards": float(r_lat_sum + term_sum), "step_reward_sum": float(r_lat_sum + term_sum),
            "formula_episode_reward": float(expected),
            "reward_consistency_error": float(ep_r - expected),
            "reward_identity_abs_err": float(id_err), "step_sum_identity_diff": float(step_id_err),
            "success_reward_component": float(comp["success_reward_component"]),
            "latency_reward_component": float(comp["latency_reward_component"]),
            "terminal_reward": float(term_sum), "terminal_reward_component": float(comp["terminal_reward_component"]),
            "step_latency_feedback_sum": float(r_lat_sum),
            "terminal_events": int(stats["terminal_events"]),
            "terminal_compensation_nonzero_count": int(stats["terminal_nonzero_events"]),
            "history_sr_raw": hist_raw, "history_sr_clipped": hist_clipped,
            "history_sr_effective": hist_eff, "latency_denominator_ms": float(B_i),
            "sr_base": float(sr_base), "sr_est_start": float(reward.sr_est), "historical_sr": float(sr_base),
            "history_len_before": int(reward.history_len),
            "alpha": float(K10_ALPHA), "beta": float(K10_BETA), "lambda_hist": 0.0,
            "d_ref_ms": D_REF_MS, "gamma": 1.0,
            "r_ref_A": float(ref_a_val), "r_ref_9A": float(ref_9a_val), "r_ref_9C": float(ref_9c_val),
            "k10_reference_reward": float(ref_a_val), "reference_k10a": float(ref_a_val),
            "r_ref_9A_k9a": float(ref_9a_val), "r_ref_9C_k9c": float(ref_9c_val),
            "zero_service_task": bool(T_now == 0),
            "zero_service_reason": (env.terminated_reason or failure_now) if T_now == 0 else None,
            "zero_service_latency_excluded": bool(T_now == 0),
            "learning_rate": float(lr_now), "lr": float(lr_now),
            "epsilon": eps_now, "exploration_rate": eps_now,
            "exploration_params": {"type": "epsilon_greedy",
                                   "epsilon_schedule": f"linear 1.0->0.05 over {args.schedule} (train_p6.epsilon)",
                                   "target_update": "standard_max_Q_target (no online argmax)" if target_mode == "standard" else target_mode,
                                   "network": ag["network_name"], "dqn_variant": args.dqn_variant,
                                   "target_sync_steps": int(cfg["target_sync_steps"]), "gamma": float(cfg["gamma"]),
                                   "n_step": NSTEP, "update_every": UPDATE_EVERY, "warmup": int(cfg["warmup"])},
            "q_loss": num_or_none(last.get("q_loss", last.get("loss_q"))) if last else None,
            "critic_loss": num_or_none(critic_loss),
            "mean_q": num_or_none(last.get("mean_q")) if last else None,
            "mean_target_q": num_or_none(last.get("mean_target_q")) if last else None,
            "td_error": num_or_none(last.get("td_error")) if last else None,
            "q_action_range": num_or_none(last.get("q_action_range")) if last else None,
            "q_std": num_or_none(last.get("q_std")) if last else None,
            "q_min": num_or_none(last.get("q_min")) if last else None,
            "q_max": num_or_none(last.get("q_max")) if last else None,
            "q_p05": num_or_none(last.get("q_p05")) if last else None,
            "q_p25": num_or_none(last.get("q_p25")) if last else None,
            "q_p50": num_or_none(last.get("q_p50")) if last else None,
            "q_p75": num_or_none(last.get("q_p75")) if last else None,
            "q_p95": num_or_none(last.get("q_p95")) if last else None,
            "value_mean": num_or_none(last.get("value_mean")) if last else None,
            "value_std": num_or_none(last.get("value_std")) if last else None,
            "value_min": num_or_none(last.get("value_min")) if last else None,
            "value_max": num_or_none(last.get("value_max")) if last else None,
            "advantage_mean": num_or_none(last.get("advantage_mean")) if last else None,
            "advantage_std": num_or_none(last.get("advantage_std")) if last else None,
            "advantage_min": num_or_none(last.get("advantage_min")) if last else None,
            "advantage_max": num_or_none(last.get("advantage_max")) if last else None,
            "advantage_range_mean": num_or_none(last.get("advantage_range_mean")) if last else None,
            "advantage_abs_mean": num_or_none(last.get("advantage_abs_mean")) if last else None,
            "replay_buffer_size": int(replay.size), "replay_size": int(replay.size),
            "global_step": int(global_step), "update_step": int(updates), "updates": int(updates),
            "update_count": int(updates), "elapsed_time": float(ep_elapsed),
            "episode_time_sec": float(ep_elapsed), "wall_clock_time": float(wall_clock),
            "gpu": str(args.device),
            "expert_selection_counts": ex, "expert_selection": ex, "expert_selection_ratio": ex_ratio,
            "mec_selection_counts": node_list, "mec_selection_ratio": mec_ratio, "model_selection": node_list,
            "feasible_mean": float(np.mean(stats["feas_counts"])) if stats["feas_counts"] else None,
            "feasible_min": int(min(stats["feas_counts"])) if stats["feas_counts"] else None,
            "coverage_mean": float(np.mean(stats["cov_counts"])) if stats["cov_counts"] else None,
            "energy_j": float(env.cumulative_energy_j),
            "buffered_reward_sum": float(stats["buffered_reward_sum"]),
            "n_learning_transitions": int(stats["n_transitions"]),
            "n_buffer_terminal": int(stats["n_buffer_terminal"]),
            "buffer_reward_matches_log": bool(buf_ok), "buffer_reward_consistency": bool(buf_ok),
            "buffer_reward_diff": float(stats["buffered_reward_sum"] - ep_r),
            "sr_m100": sr_m100, "m100_window_len": int(len(reward.hist)),
            "reward_mechanism": "K10-A unchanged", "state_mechanism": state_mechanism,
            "state_dim": state_dim,
            **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in last_stats.items()},
        }
        hist.write(json.dumps(rec, default=str) + "\n"); hist.flush()
        if ep % args.save_every == 0 or ep == args.episodes:
            extra = {"epsilon_saved": eps_now, "learning_rate_saved": float(lr_now),
                     "wall_clock_elapsed": float(wall_clock), "is_final": bool(ep == args.episodes)}
            # preserve previous complete recovery point before atomic replace
            lastp = out / "last.pt"
            if lastp.exists():
                try: shutil.copy2(lastp, out / "prev.pt")
                except Exception: pass
            save_ckpt(lastp, ag, cfg, ep, global_step, updates, perm, ptr, rng, perm_rng,
                      replay, nstep, reward.hist, state_dim, pred_sha, meta, extra)
            if ep % 500 == 0:
                save_ckpt(out / f"stage_{ep}.pt", ag, cfg, ep, global_step, updates, perm, ptr, rng, perm_rng,
                          replay, nstep, reward.hist, state_dim, pred_sha, meta,
                          {**extra, "formal_checkpoint": True})
            if ep % 1000 == 0:
                mdir = out / "checkpoints"; mdir.mkdir(exist_ok=True)
                if (out / f"stage_{ep}.pt").exists():
                    shutil.copy2(out / f"stage_{ep}.pt", mdir / f"milestone_{ep}.pt")
                try:
                    all_rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
                    st_tmp = out / f"stage_stats_ep{ep}.json.tmp"
                    st_tmp.write_text(json.dumps(stage_stats(all_rows, experiment), indent=2) + "\n")
                    os.replace(st_tmp, out / f"stage_stats_ep{ep}.json")
                except Exception as e:
                    print(f"[stage_stats warning] {type(e).__name__}: {e}", flush=True)
            tmp_st = out / "training_state.json.tmp"
            tmp_st.write_text(json.dumps({
                "experiment": experiment, "variant": variant, "config_name": variant,
                "algorithm": "dqn", "dqn_variant": args.dqn_variant, "episode": ep,
                "global_step": global_step, "updates": updates,
                "critic_updates": int(ag["critic_updates"]),
                "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
                "max_reward_identity_diff": float(max_identity_err),
                "max_step_sum_identity_diff": float(max_step_identity_err),
                "zero_service_count": int(zero_service_count),
                "epsilon": eps_now, "learning_rate": float(lr_now),
                "wall_clock_elapsed": float(wall_clock),
                "checkpoint_path": str(lastp),
            }, indent=2) + "\n")
            os.replace(tmp_st, out / "training_state.json")
    hist.close()
    final_audit = replay.audit()
    (out / "final_buffer_audit.json").write_text(json.dumps(final_audit, indent=2) + "\n")
    try:
        shutil.copy2(out / "history.jsonl", out / "history_1_6000.jsonl")
    except Exception:
        pass
    (out / "DONE").write_text("ok\n")
    (out / "training_summary.json").write_text(json.dumps({
        "experiment": experiment, "experiment_id": experiment_id, "variant": variant,
        "config_name": variant, "algorithm": "dqn", "dqn_variant": args.dqn_variant,
        "network": ag["network_name"], "target_mode": target_mode, "dueling_double": False,
        "episodes": args.episodes, "final_episode": args.episodes, "reward_family": "K10",
        "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0, "d_ref_ms": D_REF_MS, "gamma": 1.0,
        "state_dim": state_dim, "state_mechanism": state_mechanism,
        "max_reward_identity_diff": float(max_identity_err),
        "max_step_sum_identity_diff": float(max_step_identity_err),
        "zero_service_count": int(zero_service_count), "seed": args.seed,
        "n_updates": int(updates), "final_buffer_audit": final_audit,
        "num_params_online": int(dn.num_params(ag["q"])),
    }, indent=2) + "\n")
    print(f"DONE {experiment_id} eps={args.episodes} max_identity_diff={max_identity_err} zero_service={zero_service_count}", flush=True)


if __name__ == "__main__":
    main()
