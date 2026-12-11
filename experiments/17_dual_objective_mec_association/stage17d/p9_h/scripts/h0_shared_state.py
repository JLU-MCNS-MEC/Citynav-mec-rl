#!/usr/bin/env python3
"""P9-H0 shared-state replay.

Drives a fixed task subset with the Weighted05 fixed policy and, at every
state, queries all DRL policies, the three fixed policies and the five
frozen experts.  This makes all compared policies act on identical states,
unlike cross-episode comparisons after trajectories diverge.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9H = HERE.parent
STAGE17D = P9H.parent
ASSOC = STAGE17D.parent
REPO = ASSOC.parents[1]
P9G = STAGE17D / "p9_g_revised"
for p in [ASSOC / "src", ASSOC / "stage17c", ASSOC / "stage17d",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts",
          REPO / "experiments/14_mec_expert_retraining",
          REPO / "experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/scripts",
          P9G / "scripts"]:
    sys.path.insert(0, str(p))

from config17 import load_config
from env16 import build_deployment_by_map
from env17 import EpisodeEnv17
from pool17 import KEYS, load_pool
from state17 import build_state17
from nets17 import ActorCritic17, QNet17
from evaluate17 import greedy

NORM = "/data/citynav_mec/features/normalization_statistics_stage14_retrain.json"
MANIFEST = REPO / "experiments/06_closed_loop_success_rate/results/seed42/manifest.json"
SELECTION = Path("/data/citynav_mec/runs/p9g_dev_select/selection.json")
OUT = P9H / "h0_diagnosis"
PLOTS = P9H / "plots"
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
FIXED = ("min_latency", "max_quality", "weighted05")
METHODS = ALGOS + FIXED


def load_norm(path):
    raw = json.loads(Path(path).read_text())["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def state129(env, cfg, sr_base):
    v, meta = build_state17(env, cfg)
    return np.concatenate([v, np.asarray(
        [env.cumulative_coll_latency_ms / 10000.0, sr_base],
        np.float32)]).astype(np.float32), meta


def sr_base_of(algo):
    rows = [json.loads(l) for l in
            (P9G / "runs/G1-E" / algo / "history.jsonl").read_text().splitlines()][-100:]
    return float(np.mean([1.0 if r["success"] else 0.0 for r in rows]))


def load_net(method, device):
    sel = json.loads(SELECTION.read_text())[method]
    ck = torch.load(sel["ckpt"], map_location=device, weights_only=False)
    hidden = int(ck.get("config", {}).get("hidden", 256))
    pol = ck["policy"]
    if method == "dqn":
        net = QNet17(state_dim=129, hidden=hidden)
        net.load_state_dict(pol["q"]); kind = "q"
    elif method in ("ppo", "sac"):
        net = ActorCritic17(state_dim=129, hidden=hidden)
        net.load_state_dict(pol["ac"]); kind = "ac"
    else:
        net = ActorCritic17(state_dim=129, hidden=hidden)
        net.load_state_dict(pol["pi"]); kind = "ac"
    return net.to(device).eval(), kind, sel["episode"]


def choose_fixed(rows, feas, pool, policy):
    if not feas:
        return None
    if policy == "min_latency":
        return int(min(feas, key=lambda i: rows[i]["latency"]["d_coll_ms"]))
    if policy == "max_quality":
        return int(max(feas, key=lambda i: (
            pool.quality[rows[i]["model_type"]],
            -rows[i]["latency"]["d_coll_ms"])))
    q = np.asarray([pool.quality[rows[i]["model_type"]] for i in feas], float)
    d = np.asarray([rows[i]["latency"]["d_coll_ms"] for i in feas], float)
    qn = (q - q.min()) / (q.max() - q.min()) if q.max() > q.min() else np.zeros_like(q)
    dn = (d - d.min()) / (d.max() - d.min()) if d.max() > d.min() else np.zeros_like(d)
    return int(feas[int((0.5 * qn + 0.5 * (1 - dn)).argmax())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=30)
    ap.add_argument("--stride", type=int, default=83)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=12000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "8")))

    cfg = load_config(ASSOC / "configs/default.json")
    pool = load_pool("stage14r", args.device)
    env = EpisodeEnv17(build_deployment_by_map(), args.device, pool.models,
                       load_norm(NORM), cfg, flops_map=pool.flops,
                       state_e2e_from_pool=True, step_cap=200)
    env.expert_quality = dict(pool.quality)

    manifest = json.loads(MANIFEST.read_text())["tasks"]
    val = [t for t in manifest if t.get("split") == "val_seen"]
    tasks = val[::args.stride][:args.tasks]

    nets = {a: load_net(a, args.device) for a in ALGOS}
    sr_base = {a: sr_base_of(a) for a in ALGOS}

    records = []
    expert_actions = []  # per (task, step): list of 5 nav actions or None
    for task in tasks:
        env.start(task)
        done = False
        step = 0
        while not done and step < 200:
            table = env.candidate_table()
            feas = [i for i, r in enumerate(table) if r["feasible"]]
            lat = np.asarray([r["latency"]["d_coll_ms"] for r in table], float)
            mtypes = [r["model_type"] for r in table]
            acts = {}
            for a in ALGOS:
                net, kind, _ = nets[a]
                s, meta = state129(env, cfg, sr_base[a])
                acts[a] = greedy(net, kind, s, meta["feasible_mec_mask"],
                                 args.device) if feas else None
            for f in FIXED:
                acts[f] = choose_fixed(table, feas, pool, f)
            percept = env.perceive()
            exp_acts = {}
            for e in KEYS:
                cand = [i for i in feas if mtypes[i] == e]
                if not cand:
                    exp_acts[e] = None
                else:
                    j = min(cand, key=lambda i: lat[i])
                    exp_acts[e] = env.decide(j, percept)["nav_action"]
            expert_actions.append([exp_acts[e] for e in KEYS])
            row = {"task": task["episode_id"], "step": step,
                   "n_feasible": len(feas),
                   "lat_min": float(lat[feas].min()) if feas else None}
            for m in METHODS:
                a = acts[m]
                row[f"a_{m}"] = int(a) if a is not None else -1
                row[f"lat_{m}"] = float(lat[a]) if a is not None else None
                row[f"type_{m}"] = mtypes[a] if a is not None else None
            row.update({f"exp_{e}": (-1 if exp_acts[e] is None else int(exp_acts[e]))
                        for e in KEYS})
            records.append(row)
            if len(records) >= args.max_steps:
                break
            ref = acts["weighted05"]
            _, done, _ = env.step(ref)
            step += 1
        if len(records) >= args.max_steps:
            break

    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    keys = list(records[0].keys())
    with (OUT / "shared_state_steps.csv").open("w") as f:
        f.write(",".join(keys) + "\n")
        for r in records:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    # same-node and same-expert-type agreement
    agree = np.zeros((len(METHODS), len(METHODS)))
    agree_type = np.zeros_like(agree)
    for i, a in enumerate(METHODS):
        for j, b in enumerate(METHODS):
            ok = [r for r in records if r[f"a_{a}"] >= 0 and r[f"a_{b}"] >= 0]
            if ok:
                agree[i, j] = np.mean([r[f"a_{a}"] == r[f"a_{b}"] for r in ok])
                agree_type[i, j] = np.mean([r[f"type_{a}"] == r[f"type_{b}"]
                                            for r in ok])
    # expert nav-action agreement
    exp_stats = {"all_same": 0, "two": 0, "three_plus": 0, "total": 0}
    pair = {(a, b): [0, 0] for a, b in itertools.combinations(KEYS, 2)}
    for acts in expert_actions:
        vals = [a for a in acts if a is not None]
        if len(vals) < 2:
            continue
        exp_stats["total"] += 1
        n_distinct = len(set(vals))
        if n_distinct == 1:
            exp_stats["all_same"] += 1
        elif n_distinct == 2:
            exp_stats["two"] += 1
        else:
            exp_stats["three_plus"] += 1
        for a, b in itertools.combinations(KEYS, 2):
            va, vb = dict(zip(KEYS, acts))[a], dict(zip(KEYS, acts))[b]
            if va is not None and vb is not None:
                pair[(a, b)][0] += int(va == vb)
                pair[(a, b)][1] += 1
    exp_pair = {f"{a}-{b}": (v[0] / v[1] if v[1] else None)
                for (a, b), v in pair.items()}

    # regret split by expert-action unanimity
    reg_uni, reg_div = [], []
    for r in records:
        vals = [r[f"exp_{e}"] for e in KEYS if r[f"exp_{e}"] >= 0]
        if len(vals) < 2:
            continue
        unan = len(set(vals)) == 1
        for m in METHODS:
            if r[f"lat_{m}"] is not None and r["lat_min"] is not None:
                (reg_uni if unan else reg_div).append(
                    (m, r[f"lat_{m}"] - r["lat_min"]))
    reg_split = {}
    for m in METHODS:
        u = [x for mm, x in reg_uni if mm == m]
        d = [x for mm, x in reg_div if mm == m]
        reg_split[m] = {"regret_unanimous": float(np.mean(u)) if u else None,
                        "regret_divergent": float(np.mean(d)) if d else None,
                        "n_unanimous": len(u), "n_divergent": len(d)}

    summary = {"n_steps": len(records), "tasks": len(tasks),
               "same_node_agreement": {f"{a}|{b}": float(agree[i, j])
                                       for i, a in enumerate(METHODS)
                                       for j, b in enumerate(METHODS)},
               "same_type_agreement": {f"{a}|{b}": float(agree_type[i, j])
                                       for i, a in enumerate(METHODS)
                                       for j, b in enumerate(METHODS)},
               "expert_action_agreement": exp_stats,
               "expert_pairwise": exp_pair,
               "regret_split": reg_split,
               "ckpts": {a: {"episode": nets[a][2]} for a in ALGOS}}
    (OUT / "shared_state_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=160)
    im = ax.imshow(agree, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(METHODS))); ax.set_xticklabels(METHODS, rotation=30)
    ax.set_yticks(range(len(METHODS))); ax.set_yticklabels(METHODS)
    for i in range(len(METHODS)):
        for j in range(len(METHODS)):
            ax.text(j, i, f"{agree[i,j]:.2f}", ha="center", va="center",
                    color="white" if agree[i, j] < 0.6 else "black", fontsize=7)
    ax.set_title("Same-state MEC-node action agreement")
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(PLOTS / "h0_shared_state_agreement.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=160)
    tot = max(exp_stats["total"], 1)
    ax.bar(["all same", "2 actions", ">=3 actions"],
           [exp_stats["all_same"] / tot, exp_stats["two"] / tot,
            exp_stats["three_plus"] / tot])
    ax.set_ylabel("Fraction of states"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Five-expert navigation-action agreement (same state)")
    fig.tight_layout(); fig.savefig(PLOTS / "h0_expert_action_agreement.png")
    plt.close(fig)

    print(json.dumps({"steps": len(records),
                      "all_same_frac": exp_stats["all_same"] / tot,
                      "two_frac": exp_stats["two"] / tot,
                      "three_plus_frac": exp_stats["three_plus"] / tot},
                     indent=1))


if __name__ == "__main__":
    main()
