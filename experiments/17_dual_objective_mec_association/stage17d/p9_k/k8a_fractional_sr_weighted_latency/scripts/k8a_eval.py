#!/usr/bin/env python3
"""K8-A closed-loop evaluator (Dev-300 / Val-Seen / Val-Unseen, non-sharded).

Protocol k8a_dynamic_sr_v1:
  * 159-d state unchanged: dynamic historical-SR channel sr_base = (sum(last<=100
    successes)+10)/(len+20) over history window starting empty (sr_base=0.5),
    fixed within task, updated after task; reward does not use historical SR.
  * Policy frozen (deterministic actions, checksummed before/after, no updates).
  * Official evaluation uses fixed eta=25000 ms for the fractional reference
    reward: reward_offline = (25000*S - D)/80000; records reward_online (sum
    r_t) and diff; also records K7-D reference reward 0.3S+0.7(1-D/80000).
  * Original manifest order, one continuous process, never sharded.
  * Resume-safe atomic journal; validates prefix order/history/reward identity.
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
K8A = HERE.parent
P9K = HERE.parents[1]
REPO = K8A.parents[4]
K7ROOT = P9K / "k7_reward_mechanism_ablation/k7d"
for p in [HERE, P9K / "scripts"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import k_common as kc                                 # noqa: E402
import train17c as base                               # noqa: E402
from pool17 import load_pool                          # noqa: E402
from updates_p9 import act_p9, make_agents_p9         # noqa: E402
from k8a_common import (                                              # noqa: E402
    K8AReward, ref_k7d, ref_k8a_fixed, D_UPPER_MS, FIXED_REF_ETA_MS)

VAL_MANIFEST = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                    "06_closed_loop_success_rate/results/seed42/manifest.json")
DEV_MANIFEST = P9K / "k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json"
DEFAULT_OUT = Path("/data/citynav_mec/runs/p9_k/k8a_eval")
MEC_ALL_TASKS = ("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                 "mec_deployment_feasibility/results/mec_positions_k10_all_tasks.json")
PROTOCOL_VERSION = "k8a_dynamic_sr_v1"
SR_BASE_IDX = 128
CUM_LAT_IDX = 127


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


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


def read_and_validate_journal(jp, tasks, fixed_eta, d_upper):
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
        if not ln.strip():
            continue
        try:
            rows.append(json.loads(ln))
        except Exception as e:
            raise SystemExit(f"corrupt journal line in {jp}: {e}")
    if len(rows) > len(tasks):
        raise SystemExit(f"journal has {len(rows)} rows > {len(tasks)} tasks")
    hist = deque(maxlen=100)
    for i, r in enumerate(rows):
        t = tasks[i]
        if r.get("order_idx") != i or r.get("episode_id") != t["episode_id"] \
                or int(r.get("index")) != int(t["index"]):
            raise SystemExit(f"journal order mismatch row {i}: got {r.get('episode_id')} expected {t['episode_id']}")
        sr_base, sr_est = expected_sr(hist)
        if abs(float(r["sr_base_start"]) - sr_base) > 1e-9 or \
                abs(float(r["sr_est_start"]) - sr_est) > 1e-9:
            raise SystemExit(f"sr_base/sr_est mismatch row {i}: stored {r['sr_base_start']}/{r['sr_est_start']} expected {sr_base}/{sr_est}")
        off = ref_k8a_fixed(bool(r["success"]), float(r["d_sum_ms"]), fixed_eta)
        if abs(float(r.get("reward_offline", off)) - off) > 1e-5:
            raise SystemExit(f"stored reward_offline mismatch row {i}")
        if r.get("reward_online") is not None:
            if abs(float(r["reward_online"]) - off) > 1e-5:
                raise SystemExit(f"online/offline reward mismatch row {i}: online={r['reward_online']} offline={off}")
        k7 = ref_k7d(bool(r["success"]), float(r["d_sum_ms"]))
        if r.get("k7d_reference_reward") is not None and abs(float(r["k7d_reference_reward"]) - k7) > 1e-5:
            raise SystemExit(f"k7d_reference_reward mismatch row {i}")
        hist.append(1 if r["success"] else 0)
        if "hist_window_after" in r:
            if [int(x) for x in r["hist_window_after"]] != [int(x) for x in hist]:
                raise SystemExit(f"hist_window_after mismatch row {i}")
        if "hist_len_after" in r and int(r["hist_len_after"]) != len(hist):
            raise SystemExit(f"hist_len_after mismatch row {i}")
    return rows, hist


def run_drl(args, tasks, journal_path, fixed_eta, d_upper):
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    manifest = args.manifest or str(
        VAL_MANIFEST if args.split in ("val_seen", "val_unseen") else DEV_MANIFEST)
    if args.split == "val_unseen":
        os.environ.setdefault("MEC_POSITIONS_FILE", MEC_ALL_TASKS)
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
    if not ck.get("k8a"):
        raise SystemExit("K8-A evaluator requires K8-A checkpoint (k8a=True)")
    if ck.get("algorithm") != args.algorithm:
        raise SystemExit("checkpoint algorithm mismatch")
    if int(ck.get("state_dim", 0)) != 159:
        raise SystemExit("checkpoint state_dim != 159")
    ag = build_agent(args.algorithm, ck, args.device)
    ck_sha = sha256_file(args.ckpt)
    chk_before = policy_checksum(ag)
    reward = K8AReward(d_upper, eta_init=fixed_eta, window=100)
    rows_done, hist = read_and_validate_journal(journal_path, tasks, fixed_eta, d_upper)
    start = len(rows_done)
    n_expected = min(len(tasks), args.limit) if args.limit else len(tasks)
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
            ep_r = 0.0
            while not env.done:
                mask = np.asarray(meta["feasible_mec_mask"]) > 0.5
                fea.append(int(mask.sum()))
                cov.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
                lat = np.asarray(meta["candidate_service_latency_ms"], float)
                a, _, _ = act_p9(args.algorithm, ag, s, meta["feasible_mec_mask"],
                                 args.device, rng, 6000, explore=False)
                if a is None:
                    env.step(None)
                    r, _, _, _ = reward.step(env.cumulative_coll_latency_ms, True, env.success)
                    ep_r += r
                    break
                if mask.any():
                    mn = float(lat[mask].min()); mins.append(mn)
                    regrets.append(float(lat[a] - mn))
                sel[int(a)] += 1
                env.prepare(percept)
                _, done, _ = env.step(a)
                r, _, _, _ = reward.step(env.cumulative_coll_latency_ms, done, env.success)
                ep_r += r
                if not done:
                    env.clear_cache()
                    percept = env.perceive()
                    s, meta = kc.build_state(env, env_cfg, reward, percept, ctx, "pred")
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
            off = ref_k8a_fixed(success, d_sum, fixed_eta)
            k7ref = ref_k7d(success, d_sum)
            rec = {
                "protocol": PROTOCOL_VERSION, "reward_family": "K8-A",
                "split": args.split, "method": args.method,
                "task_id": task["episode_id"], "algorithm": args.algorithm,
                "policy": None, "checkpoint_episode": args.episode or None,
                "checkpoint_path": args.ckpt, "checkpoint_sha256": ck_sha,
                "manifest_sha256": args._manifest_sha,
                "task_seed": 42, "stochastic_rng_used": False,
                "eval_run_id": f"{args.split}:{args.method}",
                "fixed_eta_ms": float(fixed_eta), "d_upper_ms": float(d_upper),
                "order_idx": int(oi), "episode_id": task["episode_id"],
                "index": int(task["index"]), "map": task["map"],
                "sr_base_start": float(sr_base), "sr_est_start": sr_est_start,
                "hist_len_start": int(len(hist)), "hist_sum_start": int(sum(hist)),
                "reward_online": float(ep_r), "reward_offline": float(off),
                "reward_diff": float(ep_r - off),
                "k8a_reference_reward": float(off),
                "k7d_reference_reward": float(k7ref),
                "success": success, "failure": failure,
                "steps": int(env.step_idx), "d_sum_ms": d_sum,
                "e2e_ms_success": (d_sum if success else None),
                "mean_step_latency_ms": d_sum / max(int(env.service_attempt_count), 1),
                "service_count": int(env.service_attempt_count),
                "regret_mean": float(np.mean(regrets)) if regrets else 0.0,
                "latency_min_mean": float(np.mean(mins)) if mins else 0.0,
                "ne_m": ne, "min_dist_m": float(env.min_dist),
                "energy_j": float(env.cumulative_energy_j),
                "feasible_mean": float(np.mean(fea)) if fea else 0.0,
                "coverage_mean": float(np.mean(cov)) if cov else 0.0,
                "expert_selection": shares, "model_selection": sel.tolist(),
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
            if n % 10 == 0:
                rate = n / max(time.time() - t0, 1e-9)
                print(f"[{args.split}/{args.method}] {oi+1}/{n_expected} "
                      f"{rate*60:.1f}/min eta={(n_expected-oi-1)/max(rate,1e-9)/60:.1f}min", flush=True)
    chk_after = policy_checksum(ag)
    print(f"DONE_EVAL {args.split} {args.method} new={n} total={start+n}/{len(tasks)} "
          f"params_unchanged={chk_before == chk_after}", flush=True)
    return n, chk_before, chk_after, len(tasks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "val_seen", "val_unseen"], required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--algorithm", choices=["dqn", "sac", "td3"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--fixed-eta-ms", type=float, default=FIXED_REF_ETA_MS)
    ap.add_argument("--d-upper-ms", type=float, default=D_UPPER_MS)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-root", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    if abs(args.fixed_eta_ms - FIXED_REF_ETA_MS) > 1e-9:
        raise SystemExit("K8-A official evaluation requires fixed eta=25000 ms")
    if abs(args.d_upper_ms - D_UPPER_MS) > 1e-9:
        raise SystemExit("K8-A requires d_upper=80000 ms")
    manifest = args.manifest or str(
        VAL_MANIFEST if args.split in ("val_seen", "val_unseen") else DEV_MANIFEST)
    tasks, manifest_sha = load_tasks(args.split, manifest)
    args._manifest_sha = manifest_sha
    out_dir = Path(args.out_root) / args.split / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "journal.jsonl"
    meta = {
        "protocol": PROTOCOL_VERSION, "split": args.split, "method": args.method,
        "reward_family": "K8-A", "fixed_eta_ms": args.fixed_eta_ms,
        "d_upper_ms": args.d_upper_ms,
        "reward_formula": "G=(25000*S-D)/80000 (fixed eta reference); also log K7-D ref 0.3S+0.7(1-D/80000)",
        "manifest": manifest, "manifest_sha256": manifest_sha,
        "n_manifest_tasks": len(tasks), "limit": args.limit or None,
        "algorithm": args.algorithm, "checkpoint": args.ckpt,
        "checkpoint_episode": args.episode or None,
        "checkpoint_sha256": sha256_file(args.ckpt),
        "sr_base_state_index": SR_BASE_IDX,
        "state_layout": {"state17": [0, 127], "cum_latency_norm": CUM_LAT_IDX,
                         "sr_base": SR_BASE_IDX, "predictor_extra": [129, 159]},
        "device": args.device, "started_at": time.time(),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
    n, chk_b, chk_a, n_total = run_drl(args, tasks, jp, args.fixed_eta_ms, args.d_upper_ms)
    meta["params_sha_before"] = chk_b
    meta["params_sha_after"] = chk_a
    meta["params_unchanged"] = bool(chk_b == chk_a)
    rows, hist = read_and_validate_journal(jp, tasks, args.fixed_eta_ms, args.d_upper_ms)
    n_expected = min(len(tasks), args.limit) if args.limit else len(tasks)
    if len(rows) == n_expected:
        meta["completed"] = True
        meta["n_rows"] = len(rows)
        meta["finished_at"] = time.time()
        (out_dir / "DONE").write_text("ok\n")
        if args.limit == 0:
            (out_dir / "complete.json").write_text(json.dumps({
                "complete": True, "n_rows": len(rows), "expected": len(tasks),
                "protocol": PROTOCOL_VERSION, "reward_family": "K8-A",
                "fixed_eta_ms": args.fixed_eta_ms, "d_upper_ms": args.d_upper_ms,
                "algorithm": args.algorithm, "checkpoint_episode": args.episode or None,
                "checkpoint_sha256": meta["checkpoint_sha256"],
                "manifest_sha256": manifest_sha,
                "online_offline_max_abs_diff": max(
                    [abs(float(r.get("reward_diff", 0.0))) for r in rows] or [0.0]),
                "params_unchanged": meta["params_unchanged"],
            }, indent=1))
    else:
        meta["completed"] = False
        meta["n_rows"] = len(rows)
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"DONE_EVAL {args.split} {args.method} rows={len(rows)}/{n_expected} completed={meta['completed']}", flush=True)


if __name__ == "__main__":
    main()
