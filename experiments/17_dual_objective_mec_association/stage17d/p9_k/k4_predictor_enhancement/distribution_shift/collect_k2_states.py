#!/usr/bin/env python3
"""K4-A: collect K2 DRL closed-loop states on the independent 300-task dev set.

Runs one K2 checkpoint deterministically (no exploration), labels all five
frozen experts at every visited state, and stores the same multimodal feature
components as P9-J Dataset-R plus the 159-d K2 state.  Expert labels are only
recorded offline and are never given to the DRL policy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[1]
STAGE17D = P9K.parent
sys.path.insert(0, str(P9K / "scripts"))
sys.path.insert(0, str(STAGE17D / "p9_j/scripts"))

import j0_common as jc                                # noqa: E402
import k_common as kc                                 # noqa: E402
import train17c as base                               # noqa: E402
from updates_p9 import act_p9, make_agents_p9         # noqa: E402
from reward_p9g_linear import P9GLinearBudgetReward   # noqa: E402

KEYS = jc.KEYS
AGREE = ("small", "medium", "tm", "large")


class CollectEnv(kc.K2Env):
    """K2Env with a one-step expert-action cache for offline labelling."""

    _acts = None

    def prepare_actions(self, percept, acts):
        self.prepare(percept)
        self._acts = {str(k): int(v) for k, v in acts.items()}

    def clear_cache(self):
        super().clear_cache()
        self._acts = None

    def decide(self, node, percept):
        if self._acts is not None:
            mt = self.metrics()[int(node)].node["model_type"]
            return {"nav_action": int(self._acts[mt]), "logits": None}
        return super().decide(node, percept)


def build(device):
    pool = jc.lean_pool(device)
    cfg = jc.load_config(jc.ASSOC / "configs/default.json")
    env = CollectEnv(base.build_deployment_by_map(), device, pool.models,
                     jc.ev.load_norm_file(jc.NORM), cfg, flops_map=pool.flops,
                     state_e2e_from_pool=True, step_cap=jc.STEP_CAP)
    env.expert_quality = dict(pool.quality)
    ctx = kc.PredictorCtx(device, pool)
    return pool, cfg, env, ctx


def load_agent(algo, ckpath, device):
    ck = torch.load(ckpath, map_location="cpu", weights_only=False)
    ag = make_agents_p9(algo, device, ck["config"], int(ck["state_dim"]))
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            with torch.no_grad():
                ag["log_alpha"].copy_(v.to(ag["log_alpha"].device))
        elif k in ag:
            ag[k].load_state_dict(v)
    return ag, ck


def save_episode(path, feats, labels, metas, summary, task, policy):
    cols = {
        "state129": np.stack([f["state129"] for f in feats]),
        "state159": np.stack([f["state159"] for f in feats]),
        "cur_pool": np.stack([f["cur_pool"] for f in feats]),
        "target": np.stack([f["target"] for f in feats]),
        "hist_vis": np.stack([f["hist_vis"] for f in feats]),
        "belief": np.stack([f["belief"] for f in feats]),
        "match": np.stack([f["match"] for f in feats]),
        "landmarks": np.stack([f["landmarks"] for f in feats]),
        "uav": np.stack([f["uav"] for f in feats]),
        "hist_pose": np.stack([f["hist_pose"] for f in feats]),
        "hist_act": np.stack([f["hist_act"] for f in feats]),
        "actions": np.stack([l["actions"] for l in labels]),
        "logits": np.stack([l["logits"] for l in labels]),
        "agree": np.stack([l["agree"] for l in labels]),
        "disagree": np.asarray([l["disagree"] for l in labels], np.uint8),
        "ref_node": np.asarray([m["ref_node"] for m in metas], np.int8),
        "ref_action": np.asarray([m["ref_action"] for m in metas], np.int8),
        "d_coll": np.asarray([m["d_coll"] for m in metas], np.float32),
        "feasible": np.asarray([m["feasible"] for m in metas], np.uint8),
        "step": np.asarray([m["step"] for m in metas], np.int16),
        "n_feasible": np.asarray([m["n_feasible"] for m in metas], np.int16),
    }
    meta = {"task_index": int(task["index"]), "map": task["map"],
            "episode_id": task["episode_id"], "policy": policy,
            "success": bool(summary["success"]), "steps": summary["steps"],
            "failure": summary["failure"], "d_sum_ms": summary["d_sum_ms"],
            "types_order": list(KEYS)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.stem + ".tmp.npz")
    np.savez(tmp, **cols, meta_json=np.asarray(json.dumps(meta)))
    tmp.replace(path)


def run_episode(env, cfg, ctx, ag, algo, task, policy, rng, sr_hist):
    env.start(task)
    env.clear_cache()
    reward = P9GLinearBudgetReward(0.01, 0.99, 80000.0, 100,
                                   hist=sr_hist)
    reward.begin_episode()
    percept = env.perceive()
    s, meta = kc.build_state(env, cfg, reward, percept, ctx, "pred")
    env.prepare(percept)
    feats, labels, metas = [], [], []
    while not env.done:
        table = env.candidate_table()
        feas = [i for i, r in enumerate(table) if r["feasible"]]
        reps = jc.type_reps(table)
        acts, logits = {}, {}
        for t, rep in reps.items():
            dec = env.decide(rep, percept)
            acts[t] = int(dec["nav_action"])
            lg = dec.get("logits")
            logits[t] = (np.asarray(lg.detach().cpu())[0].astype(np.float16)
                         if lg is not None else np.zeros(4, np.float16))
        a, _, _ = act_p9(algo, ag, s, meta["feasible_mec_mask"], env.device,
                         rng, 6000, explore=False)
        feat = jc.extract_features(env, percept, s[:129])
        feat["state159"] = s.astype(np.float32)
        if a is None:
            env.step(None)
            metas.append({"ref_node": -1, "ref_type": "", "ref_action": -1,
                          "d_coll": [0.0] * 10, "feasible": [0] * 10,
                          "step": int(env.step_idx), "n_feasible": len(feas)})
        else:
            env.prepare_actions(percept, acts)
            _, done, info = env.step(a)
            metas.append({
                "ref_node": int(a),
                "ref_type": table[a]["model_type"],
                "ref_action": int(acts[table[a]["model_type"]]),
                "d_coll": [float(r["latency"]["d_coll_ms"]) for r in table],
                "feasible": [int(r["feasible"]) for r in table],
                "step": int(env.step_idx) - 1,
                "n_feasible": len(feas),
            })
        order = [t for t in KEYS if t in acts]
        labels.append({
            "actions": np.asarray([acts[t] for t in order], np.int8),
            "logits": np.asarray([logits[t] for t in order], np.float16),
            "types": np.asarray(order),
            "agree": np.asarray([int(acts[t] == acts["ts"]) for t in AGREE
                                 if t in acts], np.uint8)
            if "ts" in acts else np.zeros(4, np.uint8),
            "disagree": np.uint8(len(set(acts.values())) > 1),
        })
        feats.append(feat)
        if not env.done:
            env.clear_cache()
            percept = env.perceive()
            s, meta = kc.build_state(env, cfg, reward, percept, ctx, "pred")
            env.prepare(percept)
    summary = {"success": bool(env.success), "steps": int(env.step_idx),
               "failure": env.failure,
               "d_sum_ms": float(env.cumulative_coll_latency_ms)}
    return feats, labels, metas, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", required=True,
                    choices=["dqn", "sac", "ppo", "td3", "ddpg"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tasks", default=str(P9K / "k4_predictor_enhancement/"
                                           "datasets/k4_dev_tasks.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit-tasks", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    ckpt = args.ckpt or f"/data/citynav_mec/runs/p9_k/k2/{args.algorithm}/last.pt"
    tasks = json.loads(Path(args.tasks).read_text())["tasks"]
    if args.limit_tasks:
        tasks = tasks[:args.limit_tasks]
    tasks = tasks[args.shard::args.num_shards]
    out = Path(args.out or (f"/data/citynav_mec/runs/p9_k/k4/dataset_k/"
                            f"{args.algorithm}/shard{args.shard}"))
    hist = [json.loads(ln)["success"] for ln in
            (Path(f"/data/citynav_mec/runs/p9_k/k2/{args.algorithm}/"
                  "history.jsonl").read_text().splitlines()[-100:])
            if ln.strip()]
    pool, cfg, env, ctx = build(args.device)
    ag, ck = load_agent(args.algorithm, ckpt, args.device)
    policy = f"k2_{args.algorithm}"
    rng = np.random.default_rng(args.seed + args.shard)
    t0 = time.time()
    states = 0
    for i, task in enumerate(tasks):
        path = out / f"task_{int(task['index']):05d}.npz"
        if path.exists():
            continue
        t1 = time.time()
        feats, labels, metas, summary = run_episode(
            env, cfg, ctx, ag, args.algorithm, task, policy, rng, hist)
        save_episode(path, feats, labels, metas, summary, task, policy)
        states += len(feats)
        print(f"[{i+1}/{len(tasks)}] {args.algorithm} task={task['index']} "
              f"steps={len(feats)} success={summary['success']} "
              f"{time.time()-t1:.1f}s states={states}", flush=True)
    print(json.dumps({"algorithm": args.algorithm, "shard": args.shard,
                      "tasks": len(tasks), "states": states,
                      "seconds": round(time.time() - t0, 1),
                      "ckpt": str(ckpt),
                      "predictor_sha": ck.get("predictor_sha"),
                      "sr_hist_mean": float(np.mean(hist)) if hist else 0.5}))


if __name__ == "__main__":
    main()
