#!/usr/bin/env python3
"""P7-D: collect representative association states and all five expert actions.

A recording subclass stores the percept used for each decision; after the
environment step we call the other four frozen experts on exactly that percept.
No counterfactual transition yet; only the state/action table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
for p in [HERE,
          REPO / "experiments/17_dual_objective_mec_association/stage17c",
          REPO / "experiments/17_dual_objective_mec_association/src",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7/p7c",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts"]:
    sys.path.insert(0, str(p))

import train17c as base  # noqa: E402
from tasks_p6 import splits  # noqa: E402
from state_p7 import build_s1, build_s2  # noqa: E402
from nets17 import ActorCritic17, masked_softmax  # noqa: E402

TYPES = ["small", "medium", "ts", "tm", "large"]


class RecEnv(base.EpisodeEnv17):
    last_percept = None

    def perceive(self):
        p = super().perceive()
        self.last_percept = p
        return p


def choose_max_quality(env, pool):
    rows = env.candidate_table()
    feas = [i for i, r in enumerate(rows) if r["feasible"]]
    if not feas:
        return None
    return max(feas, key=lambda i: (pool.quality[rows[i]["model_type"]],
                                    -rows[i]["latency"]["d_coll_ms"]))


def load_ppo(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ActorCritic17(hidden=256).to(device)
    net.load_state_dict(ck["policy"]["ac"])
    net.eval()
    return net


def ppo_action(net, env, cfg, device):
    s, meta = base.build_state17(env, cfg)
    with torch.no_grad():
        logits, _ = net(torch.as_tensor(s[None], dtype=torch.float32, device=device))
        p = masked_softmax(logits, torch.as_tensor(
            meta["feasible_mec_mask"][None], dtype=torch.float32, device=device))
    return int(p[0].argmax()) if float(p.sum()) > 1e-12 else None


def expert_nodes(env):
    out = {}
    for key in TYPES:
        for i, n in enumerate(env.nodes):
            if n["model_type"] == key:
                out[key] = i
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["max_quality", "frozen_ppo"],
                    default="max_quality")
    ap.add_argument("--tasks", type=int, default=30)
    ap.add_argument("--states", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ppo-ckpt", default=str(
        REPO / "experiments/17_dual_objective_mec_association/stage17d/p6/"
               "runs/stage3/R3_ppo_fixed/best.pt"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pool = base.load_pool("p4", args.device)
    cfg = base.load_config(str(REPO / "experiments/17_dual_objective_mec_association/configs/default.json"))
    env = RecEnv(base.build_deployment_by_map(), args.device, pool.models,
                 base.load_norm(), cfg, flops_map=pool.flops,
                 state_e2e_from_pool=True, step_cap=cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    net = load_ppo(args.ppo_ckpt, args.device) if args.policy == "frozen_ppo" else None
    tasks = splits()["train"][:args.tasks]
    env.start(tasks[0])
    nodes = expert_nodes(env)
    rows = []
    for ti, task in enumerate(tasks):
        env.start(task)
        done = False
        while not done and len(rows) < args.states:
            s0, _ = base.build_state17(env, cfg)
            s1 = build_s1(env)
            s2 = build_s2(env)
            a = ppo_action(net, env, cfg, args.device) if net is not None \
                else choose_max_quality(env, pool)
            _, done, info = env.step(a)
            if a is None:
                continue
            acts = {}
            for key, ni in nodes.items():
                try:
                    dec = env.decide(ni, env.last_percept)
                    acts[key] = int(dec["nav_action"])
                except Exception:  # noqa: BLE001
                    acts[key] = -1
            rows.append({"task_index": int(task["index"]), "step": int(env.step_idx),
                         "phase": float(env.step_idx / 200.0),
                         "s0": s0.tolist(), "s1": s1.tolist(), "s2": s2.tolist(),
                         "expert_actions": acts})
        print(f"task {ti + 1}/{len(tasks)} states={len(rows)}", flush=True)
        if len(rows) >= args.states:
            break
    (out / "states.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (out / "meta.json").write_text(json.dumps({
        "policy": args.policy, "tasks": len(tasks), "states": len(rows),
        "expert_nodes": nodes, "types": TYPES}, indent=2))
    print("wrote", out / "states.jsonl", len(rows))


if __name__ == "__main__":
    main()
