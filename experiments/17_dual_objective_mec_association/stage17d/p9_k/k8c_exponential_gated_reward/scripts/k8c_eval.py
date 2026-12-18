#!/usr/bin/env python3
"""K8-C1 frozen-policy Val-Seen closed-loop evaluator (non-sharded, manifest order).

Protocol k8c1_val_seen_v1:
  * 159-d state unchanged; historical SR state channel starts EMPTY (sr_base=0.5)
    and updates after each completed val_seen task over last <=100 successes
    with Beta prior 20 (0.5), identical to training/state channel convention;
    historical SR is NOT used as a reward denominator.
  * Policy frozen (deterministic actions, explore=False), checksummed before/after;
    no gradient updates, no replay, no exploration randomness.
  * Reward = K8-C1 exponential success-gated reward: G_i = S_i*(0.3 + 0.7*exp(-D_i/10000)),
    step reward r_latency,t = 0.7*[exp(-C_t/10000)-exp(-C_{t-1}/10000)] <= 0,
    success terminal +1 once, failure terminal 0.7*[1-exp(-D_i/10000)] once;
    gamma=1; failure total reward strictly 0. Logs online/offline identity and
    unified offline references C1/C2/K8B/K7D/K8A.
  * Tasks run in original manifest order, never sharded; resume-safe atomic
    journal with prefix/order/history/reward identity validation.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, time
from collections import deque
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
K8C = HERE.parent
P9K = HERE.parents[1]
REPO = K8C.parents[4]
for p in [HERE, P9K / "scripts"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import k_common as kc                                 # noqa: E402
import train17c as base                               # noqa: E402
from pool17 import load_pool                          # noqa: E402
from updates_p9 import act_p9, make_agents_p9         # noqa: E402
from k8c_common import K8CReward, ref_c1, ref_c2, ref_k8b, D_REF_MS, WEIGHTS  # noqa: E402

VAL_MANIFEST = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                    "06_closed_loop_success_rate/results/seed42/manifest.json")
DEFAULT_OUT = Path("/data/citynav_mec/runs/p9_k/k8c_val_seen/K8-C1")
TRAINROOT = Path("/data/citynav_mec/runs/p9_k/k8c/K8-C1")
D_UPPER_K8B = 80000.0
ETA_FIXED = 25000.0
PROTOCOL_VERSION = "k8c1_val_seen_v1"
SR_BASE_IDX = 128
CUM_LAT_IDX = 127
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]


def ref_k7d(success, d_ms):
    s = 1.0 if success else 0.0
    return 0.3 * s + 0.7 * (1.0 - float(d_ms) / D_UPPER_K8B)


def ref_k8a_fixed(success, d_ms, eta=ETA_FIXED):
    s = 1.0 if success else 0.0
    return (float(eta) * s - float(d_ms)) / D_UPPER_K8B


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def load_tasks(split, manifest):
    raw = json.loads(Path(manifest).read_text())
    tasks = [t for t in raw["tasks"] if t.get("split") == split]
    return tasks, sha256_file(manifest)


def build_agent(algo, ck, device):
    ag = make_agents_p9(algo, device, ck["config"], int(ck["state_dim"]))
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            with torch.no_grad():
                ag["log_alpha"].copy_(v.to(ag["log_alpha"].device))
        elif k in ag:
            ag[k].load_state_dict(v)
    return ag


def policy_checksum(ag):
    h = hashlib.sha256()
    for k in sorted(ag):
        v = ag[k]
        if isinstance(v, torch.nn.Module):
            sd = v.state_dict()
            for name in sorted(sd):
                t = sd[name].detach().cpu().contiguous()
                h.update(k.encode()); h.update(name.encode()); h.update(t.numpy().tobytes())
        elif isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            h.update(k.encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def expected_sr(hist):
    sr_base = float((sum(hist) + 0.5 * 20.0) / (len(hist) + 20.0))
    sr_est = float(np.clip(sr_base, 0.2, 1.0))
    return sr_base, sr_est


def read_and_validate_journal(jp, tasks, alpha, beta, d_ref, limit_n):
    if not jp.exists():
        return [], deque(maxlen=100)
    data = jp.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n")
        new_len = cut + 1 if cut >= 0 else 0
        with open(jp, "r+b") as f:
            f.truncate(new_len)
        print(f"[resume] truncated incomplete trailing journal line ({len(data)-new_len} bytes)", flush=True)
        data = data[:new_len]
    rows = []
    for ln in data.decode("utf-8").splitlines():
        if not ln.strip(): continue
        try: rows.append(json.loads(ln))
        except Exception as e: raise SystemExit(f"corrupt journal line in {jp}: {e}")
    if len(rows) > limit_n:
        raise SystemExit(f"journal has {len(rows)} rows > expected {limit_n}")
    hist = deque(maxlen=100)
    for i, r in enumerate(rows):
        t = tasks[i]
        if r.get("order_idx") != i or r.get("episode_id") != t["episode_id"] or int(r.get("index")) != int(t["index"]):
            raise SystemExit(f"journal order mismatch row {i}: got {r.get('episode_id')} expected {t['episode_id']}")
        if r.get("config_name") != "K8-C1" or abs(float(r.get("alpha", -1)) - alpha) > 1e-12 or abs(float(r.get("beta", -1)) - beta) > 1e-12 or abs(float(r.get("d_ref_ms", -1)) - d_ref) > 1e-9:
            raise SystemExit(f"config/weight mismatch row {i}")
        sr_base, sr_est = expected_sr(hist)
        if abs(float(r["sr_base_start"]) - sr_base) > 1e-9 or abs(float(r["sr_est_start"]) - sr_est) > 1e-9:
            raise SystemExit(f"sr_base/sr_est mismatch row {i}: stored {r['sr_base_start']}/{r['sr_est_start']} expected {sr_base}/{sr_est}")
        s = bool(r["success"]); D = float(r["d_sum_ms"]); expu = math.exp(-D / d_ref)
        off = (alpha + beta * expu) if s else 0.0
        if abs(float(r.get("reward_offline", off)) - off) > 1e-5:
            raise SystemExit(f"stored reward_offline mismatch row {i}")
        if abs(float(r.get("reward_online", 0.0)) - off) > 1e-5:
            raise SystemExit(f"online/offline reward mismatch row {i}: online={r.get('reward_online')} offline={off}")
        if abs(float(r.get("reward_diff", 0.0))) > 1e-5:
            raise SystemExit(f"reward_diff too large row {i}")
        if (not s) and abs(float(r.get("reward_online", 0.0))) > 1e-12:
            raise SystemExit(f"failure reward nonzero row {i}")
        if int(r.get("terminal_events", 0)) != 1:
            raise SystemExit(f"terminal_events != 1 row {i}")
        for key, val in (("ref_c1", (0.3 + 0.7 * expu) if s else 0.0),
                         ("ref_c2", (0.2 + 0.8 * expu) if s else 0.0),
                         ("ref_k8b", (1.0 - D / D_UPPER_K8B) if s else 0.0)):
            if abs(float(r.get(key, val)) - val) > 1e-5:
                raise SystemExit(f"{key} mismatch row {i}")
        if abs(float(r.get("reference_k7d", ref_k7d(s, D))) - ref_k7d(s, D)) > 1e-5:
            raise SystemExit(f"k7d ref mismatch row {i}")
        if abs(float(r.get("reference_k8a", ref_k8a_fixed(s, D))) - ref_k8a_fixed(s, D)) > 1e-5:
            raise SystemExit(f"k8a ref mismatch row {i}")
        hist.append(1 if s else 0)
        if "hist_window_after" in r:
            if [int(x) for x in r["hist_window_after"]] != [int(x) for x in hist]:
                raise SystemExit(f"hist_window_after mismatch row {i}")
        if "hist_len_after" in r and int(r["hist_len_after"]) != len(hist):
            raise SystemExit(f"hist_len_after mismatch row {i}")
    return rows, hist


def run_eval(args, tasks, journal_path, alpha, beta, d_ref):
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    pool = load_pool("stage14r", args.device)
    env_cfg = base.load_config(str(
        REPO / "experiments/17_dual_objective_mec_association/stage17d/"
        "p9_g_positive_linear_reward/configs/env500.json"))
    env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                   load_norm_file("/data/citynav_mec/features/normalization_statistics_stage14_retrain.json"),
                   env_cfg, flops_map=pool.flops, state_e2e_from_pool=True,
                   step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kc.PredictorCtx(args.device, pool)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if not ck.get("k8c"):
        raise SystemExit("K8-C evaluator requires K8-C checkpoint (k8c=True)")
    if ck.get("config_name") != "K8-C1" or abs(float(ck.get("alpha", -1)) - alpha) > 1e-12 or abs(float(ck.get("beta", -1)) - beta) > 1e-12 or abs(float(ck.get("d_ref_ms", -1)) - d_ref) > 1e-9:
        raise SystemExit("checkpoint config/weights mismatch for K8-C1")
    if ck.get("algorithm") != args.algorithm:
        raise SystemExit("checkpoint algorithm mismatch")
    if int(ck.get("state_dim", 0)) != 159:
        raise SystemExit("checkpoint state_dim != 159")
    if int(ck.get("episode", -1)) != 5000:
        raise SystemExit(f"expected final 5000-episode checkpoint, got episode={ck.get('episode')}")
    ag = build_agent(args.algorithm, ck, args.device)
    ck_sha = sha256_file(args.ckpt)
    chk_before = policy_checksum(ag)
    reward = K8CReward(alpha, beta, d_ref, window=100, prior=20.0)
    n_expected = min(len(tasks), args.limit) if args.limit else len(tasks)
    rows_done, hist = read_and_validate_journal(journal_path, tasks, alpha, beta, d_ref, n_expected)
    start = len(rows_done)
    if start >= n_expected:
        print(f"[{args.split}/{args.method}] already complete {start}/{n_expected}", flush=True)
        return 0, chk_before, chk_before, len(tasks)
    reward.hist.clear(); reward.hist.extend(list(hist))
    rng = np.random.default_rng(42)
    t0 = time.time(); n = 0
    with journal_path.open("a") as jf:
        for oi in range(start, n_expected):
            task = tasks[oi]
            sr_base = reward.begin_episode()
            assert abs(sr_base - expected_sr(hist)[0]) < 1e-12
            sr_est_start = float(reward.sr_est)
            env.start(task)
            env.clear_cache()
            percept = env.perceive()
            s, meta = kc.build_state(env, env_cfg, reward, percept, ctx, "pred")
            if s.shape[0] != 159:
                raise RuntimeError(f"expected 159-d state, got {s.shape}")
            env.prepare(percept)
            regrets, fea, cov, mins = [], [], [], []
            sel = np.zeros(10, np.int64)
            ep_r = 0.0; rl_sum = 0.0; st_sum = 0.0; fc_sum = 0.0
            terminal_events = 0; n_actions = 0; no_feasible_initial = False; no_feasible_after_action = False
            while True:
                fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
                fea.append(int(fm.sum())); cov.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
                a, _, _ = act_p9(args.algorithm, ag, s, meta["feasible_mec_mask"], args.device, rng, 6000, explore=False)
                if a is None:
                    env.step(None)
                    new_d = float(env.cumulative_coll_latency_ms)
                    r, rl, st, fc, tc = reward.step(new_d, True, bool(env.success))
                    ep_r += r; rl_sum += rl; st_sum += st; fc_sum += fc; terminal_events += 1
                    if n_actions == 0: no_feasible_initial = True
                    else: no_feasible_after_action = True
                    break
                if fm.any():
                    lat = np.asarray(meta["candidate_service_latency_ms"], float)
                    mn = float(lat[fm].min()); mins.append(mn); regrets.append(float(lat[a] - mn))
                sel[int(a)] += 1; n_actions += 1
                env.prepare(percept)
                _, done, _ = env.step(a)
                new_d = float(env.cumulative_coll_latency_ms)
                r, rl, st, fc, tc = reward.step(new_d, bool(done), bool(env.success))
                ep_r += r; rl_sum += rl; st_sum += st; fc_sum += fc
                if done:
                    terminal_events += 1
                    break
                env.clear_cache()
                percept2 = env.perceive()
                s2, meta2 = kc.build_state(env, env_cfg, reward, percept2, ctx, "pred")
                if not bool(np.any(np.asarray(meta2["feasible_mec_mask"], np.float32) > 0.5)):
                    env.step(None)
                    new_d2 = float(env.cumulative_coll_latency_ms)
                    r2, rl2, st2, fc2, tc2 = reward.step(new_d2, True, bool(env.success))
                    ep_r += r2; rl_sum += rl2; st_sum += st2; fc_sum += fc2; terminal_events += 1
                    no_feasible_after_action = True
                    break
                s, meta, percept = s2, meta2, percept2
            tx, ty = float(task["target_x"]), float(task["target_y"])
            ne = float(np.hypot(env.pos[0] - tx, env.pos[1] - ty))
            shares = {}
            for i, node in enumerate(env.nodes):
                mt = node["model_type"]
                shares[mt] = shares.get(mt, 0) + int(sel[i])
            failure = env.failure
            d_sum = float(env.cumulative_coll_latency_ms)
            success = bool(env.success)
            expu = math.exp(-d_sum / d_ref)
            off = (alpha + beta * expu) if success else 0.0
            c1_ref = ref_c1(success, d_sum); c2_ref = ref_c2(success, d_sum); k8b_ref = ref_k8b(success, d_sum)
            k7ref = ref_k7d(success, d_sum); k8a_ref = ref_k8a_fixed(success, d_sum)
            if abs(ep_r - off) > 1e-6:
                raise SystemExit(f"K8-C1 episode reward identity mismatch task={task['episode_id']} online={ep_r} off={off}")
            if abs((rl_sum + st_sum + fc_sum) - ep_r) > 1e-8:
                raise SystemExit(f"step-sum identity mismatch task={task['episode_id']}")
            if terminal_events != 1:
                raise SystemExit(f"terminal events != 1 task={task['episode_id']}: {terminal_events}")
            if (not success) and abs(ep_r) > 1e-12:
                raise SystemExit(f"failure reward nonzero task={task['episode_id']}: {ep_r}")
            rec = {
                "protocol": PROTOCOL_VERSION, "reward_family": "K8-C", "config_name": "K8-C1",
                "alpha": alpha, "beta": beta, "d_ref_ms": d_ref,
                "split": args.split, "method": args.method, "task_id": task["episode_id"],
                "algorithm": args.algorithm, "policy": None,
                "checkpoint_episode": int(ck.get("episode")), "checkpoint_path": str(args.ckpt),
                "checkpoint_sha256": ck_sha, "manifest_sha256": getattr(args, "_manifest_sha", None),
                "task_seed": 42, "stochastic_rng_used": False,
                "eval_run_id": f"{args.split}:{args.method}",
                "order_idx": int(oi), "episode_id": task["episode_id"], "index": int(task["index"]),
                "map": task["map"], "sr_base_start": float(sr_base), "sr_est_start": sr_est_start,
                "hist_len_start": int(len(hist)), "hist_sum_start": int(sum(hist)),
                "reward_online": float(ep_r), "reward_offline": float(off), "reward_diff": float(ep_r - off),
                "sr_subreward": float(alpha if success else 0.0),
                "exponential_delay_subreward": float(beta * expu if success else 0.0),
                "exponential_utility": float(expu),
                "success_exponential_utility": (float(expu) if success else None),
                "cumulative_step_latency_feedback": float(rl_sum),
                "success_terminal_reward": float(st_sum), "failure_terminal_compensation": float(fc_sum),
                "terminal_compensation": float(st_sum + fc_sum), "terminal_events": int(terminal_events),
                "ref_c1": float(c1_ref), "ref_c2": float(c2_ref), "ref_k8b": float(k8b_ref),
                "reference_k7d": float(k7ref), "reference_k8a": float(k8a_ref),
                "reward_identity_abs_err": float(abs(ep_r - off)),
                "success": success, "failure": failure, "steps": int(env.step_idx),
                "d_sum_ms": d_sum, "e2e_ms_success": (d_sum if success else None),
                "mean_step_latency_ms": d_sum / max(int(env.service_attempt_count), 1),
                "service_count": int(env.service_attempt_count),
                "latency_regret_mean": float(np.mean(regrets)) if regrets else 0.0,
                "latency_min_mean": float(np.mean(mins)) if mins else 0.0,
                "ne_m": ne, "min_dist_m": float(env.min_dist), "energy_j": float(env.cumulative_energy_j),
                "feasible_mean": float(np.mean(fea)) if fea else 0.0,
                "coverage_mean": float(np.mean(cov)) if cov else 0.0,
                "expert_selection": shares, "model_selection": sel.tolist(),
                "no_feasible_initial": bool(no_feasible_initial),
                "no_feasible_after_action": bool(no_feasible_after_action),
                "reached_not_stopped": bool(failure == "step_cap" and ne <= 20.0),
                "sr_base_state_index": SR_BASE_IDX,
                "predictor_sha": ck.get("predictor_sha"),
                "deployment_file": os.environ.get("MEC_POSITIONS_FILE", "mec_positions_k10.json"),
                "state_dim": int(s.shape[0]), "timestamp": time.time(),
            }
            reward.end_episode(success)
            hist.append(1 if success else 0)
            rec["hist_window_after"] = [int(x) for x in reward.hist]
            rec["hist_len_after"] = len(reward.hist)
            rec["hist_sum_after"] = int(sum(reward.hist))
            jf.write(json.dumps(rec) + "\n"); jf.flush()
            n += 1
            if n % 10 == 0 or n == 1:
                rate = n / max(time.time() - t0, 1e-9)
                print(f"[{args.split}/{args.method}] {oi+1}/{n_expected} {rate*60:.1f}/min eta={(n_expected-oi-1)/max(rate,1e-9)/60:.1f}min", flush=True)
    chk_after = policy_checksum(ag)
    print(f"DONE_EVAL {args.split} {args.method} new={n} total={start+n}/{len(tasks)} params_unchanged={chk_before == chk_after}", flush=True)
    return n, chk_before, chk_after, len(tasks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val_seen"], default="val_seen")
    ap.add_argument("--algorithm", choices=ALGOS, required=True)
    ap.add_argument("--config-name", choices=["K8-C1"], default="K8-C1")
    ap.add_argument("--method", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--episode", type=int, default=5000)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-root", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    alpha, beta = WEIGHTS[args.config_name]
    d_ref = float(D_REF_MS)
    if args.episode != 5000:
        raise SystemExit("K8-C1 val-seen evaluation uses final 5000-episode checkpoint")
    if not args.method:
        args.method = f"k8c1_{args.algorithm}_ep5000"
    if not args.ckpt:
        args.ckpt = str(TRAINROOT / f"D_{args.algorithm}/last.pt")
    manifest = args.manifest or str(VAL_MANIFEST)
    tasks, manifest_sha = load_tasks(args.split, manifest)
    args._manifest_sha = manifest_sha
    out_dir = Path(args.out_root) / args.algorithm
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "journal.jsonl"
    if jp.exists() and jp.stat().st_size > 0:
        # resume from validated prefix; do not require empty meta rewrite
        print(f"[resume] {args.method} journal rows={sum(1 for ln in jp.read_text().splitlines() if ln.strip())}", flush=True)
    meta = {
        "protocol": PROTOCOL_VERSION, "split": args.split, "method": args.method,
        "config_name": args.config_name, "alpha": alpha, "beta": beta, "d_ref_ms": d_ref,
        "reward_family": "K8-C", "reward_formula": "G_i = S_i*[0.3 + 0.7*exp(-D_i/10000)]; failure total 0",
        "manifest": manifest, "manifest_sha256": manifest_sha, "n_manifest_tasks": len(tasks),
        "limit": args.limit or None, "algorithm": args.algorithm, "checkpoint": args.ckpt,
        "checkpoint_episode": args.episode, "checkpoint_sha256": sha256_file(args.ckpt),
        "sr_base_state_index": SR_BASE_IDX,
        "state_layout": {"state17": [0, 127], "cum_latency_norm": CUM_LAT_IDX, "sr_base": SR_BASE_IDX, "predictor_extra": [129, 159]},
        "deterministic_policy": True, "explore": False, "non_sharded_manifest_order": True,
        "device": args.device, "started_at": time.time(),
    }
    # Preserve original started_at on resume if present
    old_meta = {}
    if (out_dir / "run_meta.json").exists():
        try: old_meta = json.loads((out_dir / "run_meta.json").read_text())
        except Exception: old_meta = {}
    if old_meta.get("started_at") and jp.exists():
        meta["started_at"] = old_meta["started_at"]
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
    n, chk_b, chk_a, n_total = run_eval(args, tasks, jp, alpha, beta, d_ref)
    meta["params_sha_before"] = chk_b; meta["params_sha_after"] = chk_a
    meta["params_unchanged"] = bool(chk_b == chk_a)
    rows, hist = read_and_validate_journal(jp, tasks, alpha, beta, d_ref, min(len(tasks), args.limit) if args.limit else len(tasks))
    n_expected = min(len(tasks), args.limit) if args.limit else len(tasks)
    if len(rows) == n_expected:
        meta["completed"] = True; meta["n_rows"] = len(rows); meta["finished_at"] = time.time()
        (out_dir / "DONE").write_text("ok\n")
        if args.limit == 0:
            (out_dir / "complete.json").write_text(json.dumps({
                "complete": True, "n_rows": len(rows), "expected": len(tasks),
                "protocol": PROTOCOL_VERSION, "config_name": args.config_name,
                "alpha": alpha, "beta": beta, "d_ref_ms": d_ref,
                "algorithm": args.algorithm, "checkpoint_episode": args.episode,
                "checkpoint_sha256": meta["checkpoint_sha256"], "manifest_sha256": manifest_sha,
                "online_offline_max_abs_diff": max([abs(float(r.get("reward_diff", 0.0))) for r in rows] or [0.0]),
                "failure_reward_max_abs": max([abs(float(r.get("reward_online", 0.0))) for r in rows if not r.get("success")] or [0.0]),
                "max_identity_abs_err": max([abs(float(r.get("reward_identity_abs_err", 0.0))) for r in rows] or [0.0]),
                "params_unchanged": meta["params_unchanged"],
            }, indent=1))
    else:
        meta["completed"] = False; meta["n_rows"] = len(rows)
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"DONE_EVAL {args.split} {args.method} rows={len(rows)}/{n_expected} completed={meta['completed']}", flush=True)
    return 0 if meta["completed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
