#!/usr/bin/env python3
"""P9-J0 shared utilities: lean expert pool, task splits, feature extraction."""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CITYNAV_DATA",
                      "/data/citynav_mec/datasets/citynav_data")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9J = HERE.parent
STAGE17D = P9J.parent
ASSOC = STAGE17D.parent
REPO = ASSOC.parents[1]
P9I = STAGE17D / "p9_i"
P9G = STAGE17D / "p9_g_revised"
for p in [ASSOC / "src", ASSOC / "stage17c", ASSOC / "stage17d",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts",
          REPO / "experiments/14_mec_expert_retraining",
          REPO / "experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/scripts",
          P9G / "scripts", P9I / "scripts"]:
    sys.path.insert(0, str(p))

import eval_p9g_revised as ev                        # noqa: E402
import oracle_common as oc                           # noqa: E402
from env16 import build_deployment_by_map            # noqa: E402
from env17 import EpisodeEnv17                       # noqa: E402
from config17 import load_config                     # noqa: E402
from models import build_model                       # noqa: E402
from model11_small import SmallMEC4                  # noqa: E402
from pool17 import KEYS                              # noqa: E402
from run_closed_loop import landmark_inputs, pool_history_from_current  # noqa: E402

POOL_CFG = ASSOC / "configs/expert_pool_stage14r.json"
NORM = "/data/citynav_mec/features/normalization_statistics_stage14_retrain.json"
TRAIN_TASKS = ASSOC / "stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json"
RUNS = Path("/data/citynav_mec/runs/p9_j")
DATASET = RUNS / "dataset_r"
STEP_CAP = 200


class LeanOracleEnv(EpisodeEnv17):
    """OracleEnv17 variant: cache the percept, let decide() run normally.

    Used for prediction-driven association (J2): the predictor picks the MEC
    before the expert forward, so only ONE expert is executed per step while
    perception is still done exactly once.
    """

    _cache = None
    _percept_cache = None

    def clear_cache(self):
        self._cache = None
        self._percept_cache = None

    def prepare(self, percept, actions=None):
        self._cache = (None if actions is None else
                       {"percept": percept,
                        "actions": {str(k): int(v) for k, v in actions.items()}})
        self._percept_cache = percept

    def perceive(self):
        if self._percept_cache is not None:
            return self._percept_cache
        return super().perceive()

    def decide(self, node, percept):
        if self._cache is not None:
            mtype = self.metrics()[int(node)].node["model_type"]
            return {"nav_action": int(self._cache["actions"][mtype]),
                    "logits": None}
        return super().decide(node, percept)


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lean_pool(device: str):
    """Load the five stage14r experts without a transient GPU checkpoint copy."""
    cfg = json.loads(POOL_CFG.read_text())["experts"]
    models, flops, quality, shas = {}, {}, {}, {}
    for k in KEYS:
        e = cfg[k]
        ck = Path(e["checkpoint"])
        if not ck.exists():
            raise FileNotFoundError(ck)
        got = sha256_file(ck)
        if e.get("sha256") and got != e["sha256"]:
            raise RuntimeError(f"{k}: sha mismatch")
        m = (SmallMEC4(**e.get("kwargs", {}))
             if e["loader"] == "stage11_small_mec4" else build_model(k))
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        m.load_state_dict(sd["model"])
        del sd
        gc.collect()
        m.to(device).eval()
        for prm in m.parameters():
            prm.requires_grad_(False)
        torch.cuda.empty_cache()
        models[k] = m
        flops[k] = float(e["gflops"])
        quality[k] = float(e.get("dev_macro_f1", 0.0))
        shas[k] = got
    return SimpleNamespace(models=models, flops=flops, quality=quality,
                           sha256=shas)


def build_env(device: str, pool):
    cfg = load_config(ASSOC / "configs/default.json")
    env = LeanOracleEnv(build_deployment_by_map(), device, pool.models,
                        ev.load_norm_file(NORM), cfg, flops_map=pool.flops,
                        state_e2e_from_pool=True, step_cap=STEP_CAP)
    return env, cfg


def load_train_tasks(limit: int = 0):
    tasks = json.loads(TRAIN_TASKS.read_text())
    for t in tasks:
        t.setdefault("episode_id", f"train:{t.get('index', -1)}")
    return tasks[:limit] if limit else tasks


def make_splits(tasks, seed: int = 20261212, frac=(0.8, 0.1, 0.1)):
    """Task-level split; all trajectories/policies of a task stay together."""
    keys = np.array([int(t["index"]) for t in tasks])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tasks))
    n = len(tasks)
    n_tr = int(round(frac[0] * n))
    n_va = int(round(frac[1] * n))
    split = {}
    for pos, i in enumerate(perm):
        split[int(keys[i])] = ("train" if pos < n_tr else
                               "val" if pos < n_tr + n_va else "test")
    return split


def type_reps(table):
    """Representative node index per expert type (min latency if feasible)."""
    out = {}
    for t in KEYS:
        cand = [i for i, r in enumerate(table) if r["model_type"] == t]
        if not cand:
            continue
        out[t] = min(cand, key=lambda i: (not table[i]["feasible"],
                                          table[i]["latency"]["d_coll_ms"]))
    return out


def extract_features(env, percept, state129):
    """Feature-M components at one decision state."""
    cur_pool = pool_history_from_current(percept["cur"])[0].astype(np.float16)
    hmask = np.asarray(percept["hmask"])[0]
    vis = np.asarray(percept["vis"])[0]
    pose = np.asarray(percept["pose_h"])[0]
    act = np.asarray(percept["act_h"])[0]
    denom = max(float(hmask.sum()), 1.0)
    hist_vis = (vis * hmask[:, None]).sum(0) / denom
    hist_pose = (pose * hmask[:, None]).sum(0) / denom
    hist_act = (act * hmask[:, None]).sum(0) / denom
    gdesc = env.gdesc.detach().float().cpu().numpy()[0] if hasattr(
        env.gdesc, "detach") else np.asarray(env.gdesc)
    return {
        "state129": np.asarray(state129, np.float32),
        "cur_pool": cur_pool.astype(np.float16),
        "target": gdesc.astype(np.float16),
        "hist_vis": hist_vis.astype(np.float16),
        "belief": np.asarray(percept["belief_feat"], np.float32).reshape(-1),
        "match": np.asarray(percept["match_feat"], np.float32).reshape(-1),
        "landmarks": landmark_inputs(env.belief, env.empty_cands).reshape(-1).astype(np.float32),
        "uav": np.asarray([env.pos[0], env.pos[1], env.yaw], np.float32),
        "hist_pose": hist_pose.astype(np.float32),
        "hist_act": hist_act.astype(np.float32),
    }


def run_labeled_episode(env, pool, task, policy, cfg, sr_base=0.5):
    """Run one fixed-policy episode, labelling all five experts per step.

    Returns (features_list, labels_dict, step_meta_list, episode_summary).
    """
    env.start(task)
    env.clear_cache()
    feats, labels, metas = [], [], []
    while not env.done:
        table = env.candidate_table()
        feas = [i for i, r in enumerate(table) if r["feasible"]]
        ref_node = ev.choose_fixed(table, feas, pool, policy) if feas else None
        percept = env.perceive()
        state129, _ = ev.state129(env, cfg, sr_base)
        feat = extract_features(env, percept, state129)
        reps = type_reps(table)
        acts, logits = {}, {}
        for t, rep in reps.items():
            dec = env.decide(rep, percept)
            acts[t] = int(dec["nav_action"])
            lg = dec.get("logits")
            logits[t] = (np.asarray(lg.detach().cpu())[0].astype(np.float16)
                         if lg is not None else np.zeros(4, np.float16))
        # execute the reference policy with the cached percept/action
        if ref_node is None:
            env.step(None)
            meta = {"ref_node": -1, "ref_type": "", "ref_action": -1,
                    "d_coll": [0.0] * 10, "feasible": [0] * 10,
                    "step": int(env.step_idx), "n_feasible": len(feas)}
        else:
            env.prepare(percept, acts)
            _, _, info = env.step(ref_node)
            env.clear_cache()
            meta = {
                "ref_node": int(ref_node),
                "ref_type": table[ref_node]["model_type"],
                "ref_action": int(acts[table[ref_node]["model_type"]]),
                "d_coll": [float(r["latency"]["d_coll_ms"]) for r in table],
                "feasible": [int(r["feasible"]) for r in table],
                "step": int(env.step_idx) - 1,
                "n_feasible": len(feas),
            }
        order = [t for t in KEYS if t in acts]
        labels.append({
            "actions": np.asarray([acts[t] for t in order], np.int8),
            "logits": np.asarray([logits[t] for t in order], np.float16),
            "types": np.asarray(order),
            "agree": np.asarray([int(acts[t] == acts["ts"]) for t in
                                 ("small", "medium", "tm", "large")
                                 if t in acts], np.uint8)
            if "ts" in acts else np.zeros(4, np.uint8),
            "disagree": np.uint8(len(set(acts.values())) > 1),
        })
        feats.append(feat)
        metas.append(meta)
    summary = {"success": bool(env.success), "steps": int(env.step_idx),
               "failure": env.failure,
               "d_sum_ms": float(env.cumulative_coll_latency_ms)}
    return feats, labels, metas, summary
