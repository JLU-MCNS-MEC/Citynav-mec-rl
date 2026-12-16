#!/usr/bin/env python3
"""K7-D dynamic historical-SR state / fixed-denominator reward closed-loop evaluator.

Protocol (K7-D dynamic-SR v1):
  * Historical SR state channel is updated dynamically exactly as before
    (empty window start 0.5, last-100 Beta prior), but reward denominator is
    FIXED at 80000 (no historical SR denominator).
  * Reward: G = 0.3*S + 0.7*(1 - D/80000).
  * One continuous process per strategy/checkpoint/task set.
  * Tasks run in original manifest order, never sharded (no tasks[shard::2]).
  * Historical SR window starts EMPTY for every run: sr_base = sr_est = 0.5.
  * Before each task: sr_base = (sum(hist) + 10) / (len(hist) + 20) over the
    last <=100 successes; sr_est = clip(sr_base, 0.2, 1.0); scale = 80000*sr_est.
  * The 159-d policy state uses reward.sr_base (index 128); the reward uses
    clipped sr_est in the denominator.
  * After each task: reward.end_episode(success) appends the current task's
    success (never used to compute its own historical SR).
  * Frozen policy: weights are checksummed before/after; no updates/replay writes.
  * Per-task journal is appended atomically; resume truncates an incomplete
    trailing line and reconstructs the last-100-success window from the journal.
  * Each row logs reward_online (sum of training-style reward.step) and
    reward_offline = a*S + b*(1 - D/(80000*sr_est_start)); must match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[2]
K6ROOT = P9K / "k6_reward_weight_ablation"
for p in [P9K / "scripts", HERE, HERE.parents[1] / "scripts", HERE.parents[1] / "k7d/scripts"]:
    sys.path.insert(0, str(p))

import k_common as kc                                 # noqa: E402
from k7d_utils import K7DReward                        # noqa: E402
import train17c as base                               # noqa: E402
from pool17 import load_pool                          # noqa: E402
from updates_p9 import act_p9, make_agents_p9         # noqa: E402

VAL_MANIFEST = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                    "06_closed_loop_success_rate/results/seed42/manifest.json")
DEV_MANIFEST = (K6ROOT / "diagnostics/configs/dev300_manifest.json")
DEFAULT_OUT = Path("/data/citynav_mec/runs/p9_k/k7d_sr/eval")
SRROOT = HERE.parent
SR_PRIOR_DEFAULT = SRROOT / "reports/K7D_EXPERT_SR_PRIOR.json"
MEC_ALL_TASKS = ("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                 "mec_deployment_feasibility/results/mec_positions_k10_all_tasks.json")
STOP_RADIUS = 20.0
PROTOCOL_VERSION = "k7d_sr_fixed_v1"
STATE17_DIM = 127
CUM_LAT_IDX = 127
SR_BASE_IDX = 128
PRED_DIM = 30


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def _tie_rng(seed, task_id, decision_step):
    import hashlib
    h = hashlib.sha256(f"{seed}|{task_id}|{decision_step}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def choose_fixed(rows, feas, pool, policy, prior_values=None, seed=42,
                 task_id="", decision_step=0):
    """Fixed association policies for K7-D-SR.

    Policy names:
      min_latency: unchanged argmin d_coll_ms
      max_quality_f1 / max_quality_pure: max Macro-F1 feasible; uniform random
          tie by sha256(seed|task_id|decision_step), no latency tie-break
      max_quality_sr: max frozen expert closed-loop SR prior; same uniform
          random tie rule; never chooses infeasible node
      weighted05_f1 / weighted05: 0.5*minmax(F1) + 0.5*(1-minmax(latency))
      weighted05_sr: same with frozen SR prior replacing Macro-F1; zero-denom
          normalization and tie handling identical to Weighted05-F1
    """
    if not feas:
        return None
    if policy == "min_latency":
        return int(min(feas, key=lambda i: rows[i]["latency"]["d_coll_ms"]))
    if policy == "max_quality":
        # legacy Max-Quality reference only (not the corrected pure policy)
        return int(max(feas, key=lambda i: (
            pool.quality[rows[i]["model_type"]],
            -rows[i]["latency"]["d_coll_ms"])))
    if policy in ("max_quality_pure", "max_quality_random_tie", "max_quality_f1", "max_quality_sr"):
        if policy in ("max_quality_f1", "max_quality_pure", "max_quality_random_tie"):
            q = [float(pool.quality[rows[i]["model_type"]]) for i in feas]
        else:
            if prior_values is None:
                raise ValueError("max_quality_sr requires frozen SR prior")
            q = [float(prior_values[rows[i]["model_type"]]) for i in feas]
        qmax = max(q)
        ties = sorted([int(feas[j]) for j in range(len(feas)) if q[j] == qmax])
        if len(ties) == 1:
            return ties[0]
        rng = _tie_rng(seed, task_id, decision_step)
        return int(ties[int(rng.integers(0, len(ties)))])
    if policy in ("weighted05", "weighted05_f1", "weighted05_sr"):
        if policy in ("weighted05", "weighted05_f1"):
            q = np.asarray([pool.quality[rows[i]["model_type"]] for i in feas], float)
        else:
            if prior_values is None:
                raise ValueError("weighted05_sr requires frozen SR prior")
            q = np.asarray([prior_values[rows[i]["model_type"]] for i in feas], float)
        d = np.asarray([rows[i]["latency"]["d_coll_ms"] for i in feas], float)
        qn = ((q - q.min()) / (q.max() - q.min())) if q.max() > q.min() \
            else np.zeros_like(q)
        dn = ((d - d.min()) / (d.max() - d.min())) if d.max() > d.min() \
            else np.zeros_like(d)
        return int(feas[int((0.5 * qn + 0.5 * (1.0 - dn)).argmax())])
    raise ValueError(policy)


def load_tasks(split, manifest):
    raw = json.loads(Path(manifest).read_text())
    if split in ("val_seen", "val_unseen"):
        tasks = [t for t in raw["tasks"] if t.get("split") == split]
    else:
        tasks = list(raw["tasks"])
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
    """Deterministic checksum over all Trainable tensor parameters."""
    h = hashlib.sha256()
    if ag is None:
        return None
    for k in sorted(ag):
        v = ag[k]
        if isinstance(v, torch.nn.Module):
            sd = v.state_dict()
            for name in sorted(sd):
                t = sd[name].detach().cpu().contiguous()
                h.update(k.encode()); h.update(name.encode())
                h.update(t.numpy().tobytes())
        elif isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            h.update(k.encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def reward_offline_value(a, b, d_upper, success, d_sum):
    """K7-D fixed-denominator reward: a*S + b*(1 - D/80000), no SR denominator."""
    s = 1.0 if success else 0.0
    return float(a * s + b * (1.0 - float(d_sum) / float(d_upper)))


def expected_sr(hist):
    sr_base = float((sum(hist) + 0.5 * 20.0) / (len(hist) + 20.0))
    sr_est = float(np.clip(sr_base, 0.2, 1.0))
    return sr_base, sr_est


def read_and_validate_journal(jp, tasks, reward_a, reward_b, d_upper):
    """Load existing journal, drop trailing partial line, validate sequence."""
    if not jp.exists():
        return [], deque(maxlen=100)
    data = jp.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n")
        new_len = cut + 1 if cut >= 0 else 0
        with open(jp, "r+b") as f:
            f.truncate(new_len)
        print(f"[resume] truncated incomplete trailing journal line "
              f"({len(data) - new_len} bytes)", flush=True)
        data = data[:new_len]
    rows = []
    for ln in data.decode("utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except Exception as e:
            raise SystemExit(f"corrupt journal line in {jp}: {e}")
        rows.append(r)
    if len(rows) > len(tasks):
        raise SystemExit(f"journal has {len(rows)} rows > {len(tasks)} tasks")
    hist = deque(maxlen=100)
    for i, r in enumerate(rows):
        t = tasks[i]
        if r["order_idx"] != i or r["episode_id"] != t["episode_id"] \
                or int(r["index"]) != int(t["index"]):
            raise SystemExit(f"journal order mismatch at row {i}: "
                             f"got {r['episode_id']} expected {t['episode_id']}")
        sr_base, sr_est = expected_sr(hist)
        if abs(float(r["sr_base_start"]) - sr_base) > 1e-9 \
                or abs(float(r["sr_est_start"]) - sr_est) > 1e-9:
            raise SystemExit(f"sr_base/sr_est mismatch at row {i}: "
                             f"stored {r['sr_base_start']}/{r['sr_est_start']} "
                             f"expected {sr_base}/{sr_est}")
        off = reward_offline_value(reward_a, reward_b, d_upper,
                                   r["success"], r["d_sum_ms"])
        if r.get("reward_online") is not None:
            diff = abs(float(r["reward_online"]) - off)
            if diff > 1e-5:
                raise SystemExit(f"online/offline reward mismatch row {i}: "
                                 f"online={r['reward_online']} offline={off} "
                                 f"diff={diff}")
        if abs(float(r.get("reward_offline", off)) - off) > 1e-5:
            raise SystemExit(f"stored reward_offline mismatch row {i}")
        hist.append(1 if r["success"] else 0)
        if "hist_window_after" in r:
            if [int(x) for x in r["hist_window_after"]] != [int(x) for x in hist]:
                raise SystemExit(f"hist_window_after mismatch at row {i}")
        if "hist_len_after" in r and int(r["hist_len_after"]) != len(hist):
            raise SystemExit(f"hist_len_after mismatch at row {i}")
    return rows, hist


def make_state_and_meta(env, env_cfg, reward, ctx, args, percept):
    s, meta = kc.build_state(env, env_cfg, reward, percept, ctx, "pred")
    if s.shape[0] != 159:
        raise RuntimeError(f"expected 159-d state, got {s.shape}")
    return s, meta


def run_drl(args, tasks, journal_path, reward_a, reward_b, d_upper):
    """Run DRL evaluation; returns number of newly executed tasks."""
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    manifest = args.manifest or str(
        VAL_MANIFEST if args.split in ("val_seen", "val_unseen") else DEV_MANIFEST)
    if args.split == "val_unseen":
        os.environ.setdefault("MEC_POSITIONS_FILE", MEC_ALL_TASKS)
    pool = load_pool("stage14r", args.device)
    env_cfg = base.load_config(str(
        kc.REPO / "experiments/17_dual_objective_mec_association/stage17d/"
        "p9_g_positive_linear_reward/configs/env500.json"))
    env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                   load_norm_file("/data/citynav_mec/features/"
                                  "normalization_statistics_stage14_retrain.json"),
                   env_cfg, flops_map=pool.flops, state_e2e_from_pool=True,
                   step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kc.PredictorCtx(args.device, pool)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ag = build_agent(args.algorithm, ck, args.device)
    ck_sha = sha256_file(args.ckpt)
    chk_before = policy_checksum(ag)
    reward = K7DReward(reward_a, reward_b, d_upper, 100)
    rows_done, hist = read_and_validate_journal(
        journal_path, tasks, reward_a, reward_b, d_upper)
    start = len(rows_done)
    n_expected = min(len(tasks), args.limit) if args.limit else len(tasks)
    if start >= n_expected:
        print(f"[{args.split}/{args.method}] already complete {start}/{n_expected}",
              flush=True)
        return 0, chk_before, chk_before, len(tasks)
    # rebuild reward history window exactly
    reward.hist.clear()
    reward.hist.extend(list(hist))
    rng = np.random.default_rng(42)
    t0 = time.time()
    n = 0
    with journal_path.open("a") as jf:
        for oi in range(start, n_expected):
            task = tasks[oi]
            sr_base = reward.begin_episode()
            assert abs(sr_base - expected_sr(hist)[0]) < 1e-12
            env.start(task)
            env.clear_cache()
            percept = env.perceive()
            s, meta = make_state_and_meta(env, env_cfg, reward, ctx, args, percept)
            env.prepare(percept)
            regrets, fea, cov, mins = [], [], [], []
            sel = np.zeros(10, np.int64)
            done = False
            ep_r = 0.0
            while not env.done:
                mask = np.asarray(meta["feasible_mec_mask"]) > 0.5
                fea.append(int(mask.sum()))
                cov.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
                lat = np.asarray(meta["candidate_service_latency_ms"], float)
                a, _, _ = act_p9(args.algorithm, ag, s,
                                 meta["feasible_mec_mask"], args.device,
                                 rng, 6000, explore=False)
                if a is None:
                    env.step(None)
                    r, _, _, _ = reward.step(env.cumulative_coll_latency_ms,
                                             True, env.success)
                    ep_r += r
                    break
                if mask.any():
                    mn = float(lat[mask].min())
                    mins.append(mn)
                    regrets.append(float(lat[a] - mn))
                sel[int(a)] += 1
                env.prepare(percept)
                _, done, _ = env.step(a)
                r, _, _, _ = reward.step(env.cumulative_coll_latency_ms,
                                         done, env.success)
                ep_r += r
                if not done:
                    env.clear_cache()
                    percept = env.perceive()
                    s, meta = make_state_and_meta(env, env_cfg, reward, ctx,
                                                  args, percept)
                    env.prepare(percept)
            tx, ty = float(task["target_x"]), float(task["target_y"])
            ne = float(np.hypot(env.pos[0] - tx, env.pos[1] - ty))
            shares = {}
            for i, node in enumerate(env.nodes):
                mt = node["model_type"]
                shares[mt] = shares.get(mt, 0) + int(sel[i])
            failure = env.failure
            d_sum = float(env.cumulative_coll_latency_ms)
            success = bool(env.success)
            off = reward_offline_value(reward_a, reward_b, d_upper,
                                       success, d_sum)
            rec = {
                "protocol": PROTOCOL_VERSION,
                "reward_family": "K7-D", "reward_denominator": "fixed_80000_no_SR",
                "split": args.split, "method": args.method,
                "task_id": task["episode_id"],
                "algorithm": args.algorithm, "policy": None,
                "checkpoint_episode": args.episode or None,
                "checkpoint_path": args.ckpt,
                "checkpoint_sha256": ck_sha,
                "manifest_sha256": getattr(args, "_manifest_sha", None),
                "task_seed": 42, "stochastic_rng_used": False,
                "eval_run_id": f"{args.split}:{args.method}",
                "reward_family": args.reward_family,
                "reward_a": float(reward_a), "reward_b": float(reward_b),
                "d_upper_ms": float(d_upper),
                "order_idx": int(oi), "episode_id": task["episode_id"],
                "index": int(task["index"]), "map": task["map"],
                "sr_base_start": float(sr_base),
                "sr_est_start": float(reward.sr_est),
                "hist_len_start": int(len(hist)),
                "hist_sum_start": int(sum(hist)),
                "reward_online": float(ep_r),
                "reward_offline": float(off),
                "reward_diff": float(ep_r - off),
                "success": success, "failure": failure,
                "steps": int(env.step_idx),
                "d_sum_ms": d_sum,
                "e2e_ms_success": (d_sum if success else None),
                "mean_step_latency_ms": d_sum / max(int(env.service_attempt_count), 1),
                "service_count": int(env.service_attempt_count),
                "regret_mean": float(np.mean(regrets)) if regrets else 0.0,
                "latency_min_mean": float(np.mean(mins)) if mins else 0.0,
                "ne_m": ne, "min_dist_m": float(env.min_dist),
                "energy_j": float(env.cumulative_energy_j),
                "feasible_mean": float(np.mean(fea)) if fea else 0.0,
                "coverage_mean": float(np.mean(cov)) if cov else 0.0,
                "expert_selection": shares,
                "model_selection": sel.tolist(),
                "reached_not_stopped": bool(failure == "step_cap"
                                            and ne <= STOP_RADIUS),
                "sr_base_state_index": SR_BASE_IDX,
                "predictor_sha": ck.get("predictor_sha"),
                "deployment_file": os.environ.get("MEC_POSITIONS_FILE",
                                                  "mec_positions_k10.json"),
                "state_dim": int(s.shape[0]),
                "timestamp": time.time(),
            }
            reward.end_episode(success)
            hist.append(1 if success else 0)
            rec["hist_window_after"] = [int(x) for x in reward.hist]
            rec["hist_len_after"] = len(reward.hist)
            rec["hist_sum_after"] = int(sum(reward.hist))
            jf.write(json.dumps(rec) + "\n")
            jf.flush()
            n += 1
            if n % 10 == 0:
                rate = n / max(time.time() - t0, 1e-9)
                print(f"[{args.split}/{args.method}] {oi+1}/{n_expected} "
                      f"{rate*60:.1f}/min eta={(n_expected-oi-1)/max(rate,1e-9)/60:.1f}min",
                      flush=True)
    chk_after = policy_checksum(ag)
    print(f"DONE_EVAL {args.split} {args.method} new={n} total={start+n}/{len(tasks)} "
          f"params_unchanged={chk_before == chk_after}", flush=True)
    return n, chk_before, chk_after, len(tasks)


def run_fixed(args, tasks, journal_path, reward_a, reward_b, d_upper, prior_values=None, prior_meta=None):
    """Fixed-strategy dynamic-SR evaluator (for equivalence checks / optional reruns)."""
    manifest = args.manifest or str(
        VAL_MANIFEST if args.split in ("val_seen", "val_unseen") else DEV_MANIFEST)
    if args.split == "val_unseen":
        os.environ.setdefault("MEC_POSITIONS_FILE", MEC_ALL_TASKS)
    pool = load_pool("stage14r", args.device)
    env_cfg = base.load_config(str(
        kc.REPO / "experiments/17_dual_objective_mec_association/stage17d/"
        "p9_g_positive_linear_reward/configs/env500.json"))
    env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                   load_norm_file("/data/citynav_mec/features/"
                                  "normalization_statistics_stage14_retrain.json"),
                   env_cfg, flops_map=pool.flops, state_e2e_from_pool=True,
                   step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    reward = K7DReward(reward_a, reward_b, d_upper, 100)
    rows_done, hist = read_and_validate_journal(
        journal_path, tasks, reward_a, reward_b, d_upper)
    start = len(rows_done)
    n_expected = min(len(tasks), args.limit) if args.limit else len(tasks)
    if start >= n_expected:
        print(f"[{args.split}/{args.method}] already complete {start}/{n_expected}",
              flush=True)
        return 0, None, None, len(tasks)
    reward.hist.clear(); reward.hist.extend(list(hist))
    t0 = time.time(); n = 0
    with journal_path.open("a") as jf:
        for oi in range(start, n_expected):
            task = tasks[oi]
            sr_base = reward.begin_episode()
            env.start(task)
            env.clear_cache()
            regrets, fea, cov, mins = [], [], [], []
            sel = np.zeros(10, np.int64)
            ep_r = 0.0; done = False
            decision_step = 0
            while not env.done:
                rows = env.candidate_table()
                feas = [i for i, r in enumerate(rows) if r["feasible"]]
                fea.append(len(feas))
                cov.append(int(sum(1 for r in rows if r["coverage_valid"])))
                a = choose_fixed(rows, feas, pool, args.policy,
                                 prior_values=prior_values,
                                 seed=42, task_id=task["episode_id"],
                                 decision_step=decision_step)
                decision_step += 1
                lat = np.asarray([r["latency"]["d_coll_ms"] for r in rows], float)
                if feas:
                    mn = float(min(lat[i] for i in feas))
                    mins.append(mn)
                    if a is not None:
                        regrets.append(float(lat[a] - mn))
                if a is None:
                    env.step(None)
                    r, _, _, _ = reward.step(env.cumulative_coll_latency_ms,
                                             True, env.success)
                    ep_r += r
                    break
                sel[int(a)] += 1
                _, done, _ = env.step(a)
                r, _, _, _ = reward.step(env.cumulative_coll_latency_ms,
                                         done, env.success)
                ep_r += r
            tx, ty = float(task["target_x"]), float(task["target_y"])
            ne = float(np.hypot(env.pos[0] - tx, env.pos[1] - ty))
            shares = {}
            for i, node in enumerate(env.nodes):
                mt = node["model_type"]
                shares[mt] = shares.get(mt, 0) + int(sel[i])
            failure = env.failure
            d_sum = float(env.cumulative_coll_latency_ms)
            success = bool(env.success)
            off = reward_offline_value(reward_a, reward_b, d_upper,
                                       success, d_sum)
            rec = {
                "protocol": PROTOCOL_VERSION,
                "reward_family": "K7-D", "reward_denominator": "fixed_80000_no_SR",
                "split": args.split, "method": args.method,
                "task_id": task["episode_id"],
                "algorithm": None, "policy": args.policy,
                "checkpoint_episode": None, "checkpoint_path": None,
                "checkpoint_sha256": None,
                "manifest_sha256": getattr(args, "_manifest_sha", None),
                "task_seed": 42, "stochastic_rng_used": False,
                "eval_run_id": f"{args.split}:{args.method}",
                "reward_family": args.reward_family,
                "reward_a": float(reward_a), "reward_b": float(reward_b),
                "d_upper_ms": float(d_upper),
                "order_idx": int(oi), "episode_id": task["episode_id"],
                "index": int(task["index"]), "map": task["map"],
                "sr_base_start": float(sr_base),
                "sr_est_start": float(reward.sr_est),
                "hist_len_start": int(len(hist)),
                "hist_sum_start": int(sum(hist)),
                "reward_online": float(ep_r),
                "reward_offline": float(off),
                "reward_diff": float(ep_r - off),
                "success": success, "failure": failure,
                "steps": int(env.step_idx),
                "d_sum_ms": d_sum,
                "e2e_ms_success": (d_sum if success else None),
                "mean_step_latency_ms": d_sum / max(int(env.service_attempt_count), 1),
                "service_count": int(env.service_attempt_count),
                "regret_mean": float(np.mean(regrets)) if regrets else 0.0,
                "latency_min_mean": float(np.mean(mins)) if mins else 0.0,
                "ne_m": ne, "min_dist_m": float(env.min_dist),
                "energy_j": float(env.cumulative_energy_j),
                "feasible_mean": float(np.mean(fea)) if fea else 0.0,
                "coverage_mean": float(np.mean(cov)) if cov else 0.0,
                "expert_selection": shares,
                "model_selection": sel.tolist(),
                "reached_not_stopped": bool(failure == "step_cap"
                                            and ne <= STOP_RADIUS),
                "sr_base_state_index": SR_BASE_IDX,
                "predictor_sha": None,
                "deployment_file": os.environ.get("MEC_POSITIONS_FILE",
                                                  "mec_positions_k10.json"),
                "state_dim": None,
                "prior_json": (prior_meta or {}).get("path"),
                "prior_sha256": (prior_meta or {}).get("sha256"),
                "prior_frozen": (prior_meta or {}).get("frozen"),
                "quality_source": args.policy,
                "timestamp": time.time(),
            }
            reward.end_episode(success)
            hist.append(1 if success else 0)
            rec["hist_window_after"] = [int(x) for x in reward.hist]
            rec["hist_len_after"] = len(reward.hist)
            rec["hist_sum_after"] = int(sum(reward.hist))
            jf.write(json.dumps(rec) + "\n")
            jf.flush()
            n += 1
            if n % 10 == 0:
                rate = n / max(time.time() - t0, 1e-9)
                print(f"[{args.split}/{args.method}] {oi+1}/{n_expected} "
                      f"{rate*60:.1f}/min", flush=True)
    print(f"DONE_EVAL {args.split} {args.method} new={n} total={start+n}/{len(tasks)}",
          flush=True)
    return n, None, None, len(tasks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "val_seen", "val_unseen"], required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--algorithm", default="",
                    choices=["", "dqn", "sac", "ppo", "td3", "ddpg"])
    ap.add_argument("--policy", default="",
                    choices=["", "min_latency", "max_quality", "max_quality_pure",
                             "max_quality_f1", "max_quality_sr", "weighted05",
                             "weighted05_f1", "weighted05_sr"])
    ap.add_argument("--prior-json", default=str(SR_PRIOR_DEFAULT))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--reward-family", default="k7d", choices=["k7d"])
    ap.add_argument("--reward-a", type=float, default=0.3)
    ap.add_argument("--reward-b", type=float, default=0.7)
    ap.add_argument("--d-upper-ms", type=float, default=80000.0)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-root", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    if bool(args.algorithm) == bool(args.policy):
        raise SystemExit("specify exactly one of --algorithm or --policy")
    if args.algorithm and not args.ckpt:
        raise SystemExit("--ckpt required for DRL")
    if abs(args.reward_a - 0.3) > 1e-9 or abs(args.reward_b - 0.7) > 1e-9:
        raise SystemExit("K7-D evaluator requires reward_a=0.3, reward_b=0.7")
    manifest = args.manifest or str(
        VAL_MANIFEST if args.split in ("val_seen", "val_unseen") else DEV_MANIFEST)
    tasks, manifest_sha = load_tasks(args.split, manifest)
    args._manifest_sha = manifest_sha
    prior_values = None; prior_meta = None
    if args.policy in ("max_quality_sr", "weighted05_sr"):
        pp = Path(args.prior_json)
        if not pp.exists():
            raise SystemExit(f"frozen SR prior missing: {pp}")
        prior = json.loads(pp.read_text())
        if not prior.get("frozen"):
            raise SystemExit("SR prior json is not marked frozen")
        if not prior.get("no_val_seen_or_val_unseen_used"):
            raise SystemExit("SR prior must not use Val-Seen/Val-Unseen")
        prior_values = {k: float(v["Q_SR"]) for k, v in prior["experts"].items()}
        if set(prior_values) != {"small", "medium", "ts", "tm", "large"}:
            raise SystemExit(f"SR prior expert keys invalid: {sorted(prior_values)}")
        prior_meta = {"path": str(pp), "sha256": sha256_file(pp), "frozen": True,
                      "values": prior_values,
                      "calibration_task_manifest_sha256": prior.get("calibration_task_manifest_sha256")}
        print("PRIOR_LOADED", prior_meta["sha256"], prior_values, flush=True)
    out_dir = Path(args.out_root) / args.split / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "journal.jsonl"
    meta = {
        "protocol": PROTOCOL_VERSION, "split": args.split,
        "method": args.method,
        "reward_formula": "G=0.3*S+0.7*(1-D/80000); no historical SR denominator",
        "reward_denominator": "fixed_80000_no_SR", "manifest": manifest,
        "manifest_sha256": manifest_sha, "n_manifest_tasks": len(tasks),
        "limit": args.limit or None, "reward_family": args.reward_family,
        "reward_a": args.reward_a, "reward_b": args.reward_b,
        "d_upper_ms": args.d_upper_ms,
        "sr_base_state_index": SR_BASE_IDX,
        "state_layout": {"state17": [0, 127], "cum_latency_norm": CUM_LAT_IDX,
                         "sr_base": SR_BASE_IDX, "predictor_extra": [129, 159]},
        "algorithm": args.algorithm or None, "policy": args.policy or None,
        "checkpoint": args.ckpt or None, "checkpoint_episode": args.episode or None,
        "device": args.device, "started_at": time.time(),
        "prior": prior_meta,
    }
    if args.algorithm:
        meta["checkpoint_sha256"] = sha256_file(args.ckpt)
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
    if args.algorithm:
        n, chk_b, chk_a, n_total = run_drl(args, tasks, jp, args.reward_a,
                                           args.reward_b, args.d_upper_ms)
        meta["params_sha_before"] = chk_b
        meta["params_sha_after"] = chk_a
        meta["params_unchanged"] = (chk_b == chk_a)
    else:
        n, _, _, n_total = run_fixed(args, tasks, jp, args.reward_a,
                                     args.reward_b, args.d_upper_ms,
                                     prior_values=prior_values, prior_meta=prior_meta)
    # final validation of full journal (or prefix for --limit smoke)
    rows, hist = read_and_validate_journal(jp, tasks, args.reward_a,
                                           args.reward_b, args.d_upper_ms)
    n_expected = min(len(tasks), args.limit) if args.limit else len(tasks)
    if len(rows) == n_expected:
        meta["completed"] = True
        meta["n_rows"] = len(rows)
        meta["finished_at"] = time.time()
        (out_dir / "DONE").write_text("ok\n")
        if args.limit == 0:
            (out_dir / "complete.json").write_text(json.dumps(
                {"complete": True, "n_rows": len(rows),
                 "expected": len(tasks), "reward_a": args.reward_a,
                 "reward_b": args.reward_b,
                 "online_offline_max_abs_diff": max(
                     abs(float(r.get("reward_diff", 0.0))) for r in rows) if rows else 0.0,
                 "params_unchanged": meta.get("params_unchanged")}, indent=1))
    else:
        meta["completed"] = False
        meta["n_rows"] = len(rows)
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"DONE_EVAL {args.split} {args.method} rows={len(rows)}/{n_expected} "
          f"completed={meta['completed']}", flush=True)


if __name__ == "__main__":
    main()
