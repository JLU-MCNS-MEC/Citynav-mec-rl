#!/usr/bin/env python3
"""Stage 17D-P9-K11 shared code: K10-A reward (unchanged), 159/164 state
constructors for K11-A/K11-B, frozen expert closed-loop SR prior loader,
data/report paths and state-layout audit metadata."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
K11_ROOT = HERE.parent
P9K = K11_ROOT.parent
K10_ROOT = P9K / "k10_additive_single_step_latency"
K10A_DIR = K10_ROOT / "k10a_dev300_val_seen"
REPO = K10_ROOT.parents[4]
K7D_SR_DIR = P9K / "k7_reward_mechanism_ablation/k7d_sr"

for _p in [
    str(K10_ROOT / "scripts"),
    str(P9K / "scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/src"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17c"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_revised/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_j/scripts"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import k_common as kc                                    # noqa: E402
import j0_common as jc                                   # noqa: E402
import train17c as base                                  # noqa: E402
from k10_common import (K10Reward, ref_k10a, D_REF_MS, K10_ALPHA, K10_BETA,
                        HIST_WINDOW, HIST_PRIOR_WEIGHT, sr_estimate)  # noqa: E402

VARIANTS = ["K10-A", "K11-A", "K11-B"]
K11_VARIANTS = ["K11-A", "K11-B"]
ALGOS = ["dqn", "ddpg", "ppo"]
ALGO_DISPLAY = {"dqn": "DQN", "ddpg": "DDPG", "ppo": "PPO"}
EXPERT_ORDER = list(kc.TYPES)  # ["small","medium","ts","tm","large"]
CANDIDATE_EPISODES = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
ENV_CONFIG_PATH = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json"
NORM_FILE = Path("/data/citynav_mec/features/normalization_statistics_stage14_retrain.json")
POOL_VERSION = "stage14r"
POOL_CONFIG_PATH = REPO / "experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json"
EXPERT_PRIOR_PATH = K7D_SR_DIR / "reports/K7D_EXPERT_SR_PRIOR.json"
K7D_SR_PRIOR_CONFIG = K7D_SR_DIR / "configs/k7d_sr_config.json"
DEV300_MANIFEST = P9K / "k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json"
VAL_SEEN_MANIFEST = REPO / "experiments/06_closed_loop_success_rate/results/42/manifest.json" if False else REPO / "experiments/06_closed_loop_success_rate/results/seed42/manifest.json"
# K10-A training protocol task files (same as K10-A).
TRAIN_TASKS = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json"
ROUND_ORDERS = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/round_orders.json"
TRAIN_CONFIG = REPO / "experiments/17_dual_objective_mec_association/stage17c/train_config.json"
SERVER_RUN_ROOT = Path("/data/citynav_mec/runs/p9_k/k11")
SERVER_LOG_DIR = Path("/data/citynav_mec/logs/p9_k11")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


def now_bjt() -> str:
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def load_expert_quality_tables():
    """Read frozen historical expert closed-loop SR prior and current pool
    Macro-F1 quality vector from original files (no hand-entered values)."""
    prior_p = Path(EXPERT_PRIOR_PATH)
    prior = json.loads(prior_p.read_text())
    if not prior.get("frozen"):
        raise ValueError("K7-D-SR expert SR prior is not frozen")
    if not prior.get("no_val_seen_or_val_unseen_used"):
        raise ValueError("expert SR prior claims Val-Seen/Val-Unseen use")
    pool_cfg = json.loads(Path(POOL_CONFIG_PATH).read_text())
    q_sr = np.asarray([float(prior["experts"][k]["Q_SR"]) for k in EXPERT_ORDER], np.float32)
    q_f1 = np.asarray([float(pool_cfg["experts"][k]["dev_macro_f1"]) for k in EXPERT_ORDER], np.float32)
    # Verify expert checkpoint SHA256 and order consistency.
    expert_checks = {}
    for k in EXPERT_ORDER:
        pe = prior["experts"][k]
        ce = pool_cfg["experts"][k]
        if str(pe["checkpoint"]) != str(ce["checkpoint"]):
            raise ValueError(f"expert checkpoint path mismatch for {k}")
        if pe["checkpoint_sha256"] != ce["sha256"]:
            raise ValueError(f"expert checkpoint sha mismatch between prior and pool config for {k}")
        if pe["closed_loop_n_tasks"] != 300:
            raise ValueError(f"expert SR prior calibration n != 300 for {k}")
        expert_checks[k] = {
            "expert_name": pe["expert_name"], "checkpoint": pe["checkpoint"],
            "checkpoint_sha256": pe["checkpoint_sha256"],
            "closed_loop_success_count": int(pe["closed_loop_success_count"]),
            "closed_loop_n_tasks": int(pe["closed_loop_n_tasks"]),
            "Q_SR": float(pe["Q_SR"]), "dev_macro_f1": float(ce["dev_macro_f1"]),
            "prior_journal_sha256": pe.get("journal_sha256"),
            "prior_calibration_task_set": pe.get("calibration_task_set"),
        }
    return {
        "prior_path": str(prior_p), "prior_sha256": sha256_file(prior_p),
        "prior_raw": prior, "pool_config_path": str(POOL_CONFIG_PATH),
        "pool_config_sha256": sha256_file(POOL_CONFIG_PATH),
        "expert_checks": expert_checks,
        "q_sr": q_sr, "q_f1": q_f1,
        "order": list(EXPERT_ORDER),
    }


def make_k11_reward() -> K10Reward:
    """Exact K10-A reward implementation (unchanged)."""
    return K10Reward("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS,
                     window=HIST_WINDOW, prior=HIST_PRIOR_WEIGHT)


def state_dim_for(variant: str) -> int:
    if variant == "K10-A":
        return 159
    if variant == "K11-A":
        return 159
    if variant == "K11-B":
        return 164
    raise ValueError(variant)


def _state129_and_predictions(env, env_cfg, reward, percept, ctx):
    v, meta = base.build_state17(env, env_cfg)
    s129 = np.concatenate([v, np.asarray(
        [env.cumulative_coll_latency_ms / 10000.0, reward.sr_base], np.float32)]).astype(np.float32)
    if s129.shape[0] != 129:
        raise RuntimeError(f"expected 129 dims before predictor features, got {s129.shape}")
    feat = jc.extract_features(env, percept, s129)
    x = ctx.featurize(feat)
    probs, agree, dis = ctx.predict(x)
    return s129, meta, probs, agree, dis


def assemble_state_k11(base_part, q_sr, q_f1, variant):
    """Pure state assembly from the 154-d base (129 env/history + 25 predictor)."""
    base_part = np.asarray(base_part, np.float32)
    q_sr = np.asarray(q_sr, np.float32)
    q_f1 = np.asarray(q_f1, np.float32)
    if base_part.shape != (154,):
        raise ValueError(f"base_part must be 154-d, got {base_part.shape}")
    if q_sr.shape != (5,) or q_f1.shape != (5,):
        raise ValueError(f"quality vectors must be 5-d, got {q_sr.shape}/{q_f1.shape}")
    if variant == "K10-A":
        s = np.concatenate([base_part, q_f1]).astype(np.float32)
    elif variant == "K11-A":
        s = np.concatenate([base_part, q_sr]).astype(np.float32)
    elif variant == "K11-B":
        s = np.concatenate([base_part, q_f1, q_sr]).astype(np.float32)
    else:
        raise ValueError(variant)
    exp_dim = state_dim_for(variant)
    if s.shape != (exp_dim,):
        raise RuntimeError(f"{variant} state dim {s.shape} != {exp_dim}")
    if not np.all(np.isfinite(s)):
        raise RuntimeError(f"{variant} state contains non-finite values")
    return s


def build_state_k11(env, env_cfg, reward, percept, ctx, variant, q_sr,
                    q_f1=None, return_meta_extra=False):
    """Build exact K10-A / K11-A / K11-B state.

    Layout:
      [0:127]  Stage-17 base 127-d state (unchanged)
      [127]    cumulative_coll_latency_ms/10000
      [128]    reward.sr_base (history SR raw, unchanged)
      [129:149] predictor action probabilities 5x4 (dynamic)
      [149:153] predictor agreement 4 (dynamic)
      [153]    predictor disagreement 1 (dynamic)
      [154:159] expert quality:
          K10-A / K11-B: pool Macro-F1 [small,medium,ts,tm,large]
          K11-A:          frozen expert closed-loop SR q_SR [same order]
      K11-B appends [159:164] q_SR (closed-loop SR), keeping original F1 at 154:159.
    """
    q_sr = np.asarray(q_sr, np.float32)
    if q_sr.shape != (5,):
        raise ValueError(f"q_sr shape must be (5,), got {q_sr.shape}")
    if q_f1 is None:
        q_f1 = np.asarray(ctx.quality, np.float32)
    q_f1 = np.asarray(q_f1, np.float32)
    if q_f1.shape != (5,):
        raise ValueError(f"q_f1 shape must be (5,), got {q_f1.shape}")
    s129, meta, probs, agree, dis = _state129_and_predictions(env, env_cfg, reward, percept, ctx)
    base_part = np.concatenate([s129, probs.astype(np.float32),
                                agree.astype(np.float32), np.asarray([dis], np.float32)]).astype(np.float32)
    if base_part.shape[0] != 154:
        raise RuntimeError(f"base_part length {base_part.shape[0]} != 154")
    s = assemble_state_k11(base_part, q_sr, q_f1, variant)
    if return_meta_extra:
        extra = {
            "s129": s129, "predictor_probs": np.asarray(probs, np.float32),
            "predictor_agree": np.asarray(agree, np.float32), "predictor_disagree": float(dis),
            "q_f1": q_f1, "q_sr": q_sr,
        }
        return s, meta, extra
    return s, meta


def state_layout(variant):
    r = [
        {"name": "stage16_base_state_74", "start": 0, "end": 74, "dim": 74,
         "source": "Stage-16 state_features: UAV pos/steps/recent e2e + 10 MEC relative dx,dy,distance,comm,inf,e2e,available",
         "varies": True, "normalized": "partially scaled in state_features (no extra input standardization)", "expert_quality": False, "predictor": False},
        {"name": "normalized_remaining_energy", "start": 74, "end": 75, "dim": 1, "source": "env.remaining_energy_j/initial_energy_j", "varies": True, "normalized": "ratio in [0,1]", "expert_quality": False, "predictor": False},
        {"name": "normalized_consumed_energy", "start": 75, "end": 76, "dim": 1, "source": "env.cumulative_energy_j/task_budget", "varies": True, "normalized": "ratio", "expert_quality": False, "predictor": False},
        {"name": "remaining_energy_scaled_1e5", "start": 76, "end": 77, "dim": 1, "source": "env.remaining_energy_j/1e5", "varies": True, "normalized": "scaled raw energy", "expert_quality": False, "predictor": False},
        {"name": "candidate_service_latency_10", "start": 77, "end": 87, "dim": 10, "source": "pre-decision candidate d_coll_ms / d_max_ms for 10 MEC nodes", "varies": True, "normalized": "divided by d_max_ms=400", "expert_quality": False, "predictor": False},
        {"name": "candidate_energy_cost_10", "start": 87, "end": 97, "dim": 10, "source": "candidate service energy / task_energy_budget", "varies": True, "normalized": "divided by task budget", "expert_quality": False, "predictor": False},
        {"name": "deadline_valid_mask_10", "start": 97, "end": 107, "dim": 10, "source": "candidate deadline_valid (d_coll<=400ms)", "varies": True, "normalized": "binary", "expert_quality": False, "predictor": False},
        {"name": "coverage_valid_mask_10", "start": 107, "end": 117, "dim": 10, "source": "candidate coverage_valid (distance<=500m)", "varies": True, "normalized": "binary", "expert_quality": False, "predictor": False},
        {"name": "feasible_mec_mask_10", "start": 117, "end": 127, "dim": 10, "source": "coverage & deadline & energy feasible mask", "varies": True, "normalized": "binary", "expert_quality": False, "predictor": False},
        {"name": "cumulative_coll_latency_scaled", "start": 127, "end": 128, "dim": 1, "source": "env.cumulative_coll_latency_ms/10000", "varies": True, "normalized": "divided by 10000", "expert_quality": False, "predictor": False},
        {"name": "history_task_sr_feature", "start": 128, "end": 129, "dim": 1, "source": "reward.sr_base = H_raw of previous tasks (DRL history SR, NOT expert SR)", "varies": True, "normalized": "raw Beta-smoothed [0,1]", "expert_quality": False, "predictor": False},
        {"name": "predictor_action_probabilities_5x4", "start": 129, "end": 149, "dim": 20, "source": "frozen predictor J1A_M softmax over 4 nav actions for 5 experts (order small,medium,ts,tm,large)", "varies": True, "normalized": "softmax probabilities", "expert_quality": False, "predictor": True},
        {"name": "predictor_agreement_4", "start": 149, "end": 153, "dim": 4, "source": "frozen J1BC_M sigmoid agreement vs Transformer-S for small,medium,tm,large", "varies": True, "normalized": "sigmoid [0,1]", "expert_quality": False, "predictor": True},
        {"name": "predictor_disagreement", "start": 153, "end": 154, "dim": 1, "source": "frozen J1BC_M sigmoid disagreement among experts", "varies": True, "normalized": "sigmoid [0,1]", "expert_quality": False, "predictor": True},
    ]
    if variant == "K11-A":
        r.append({"name": "expert_closed_loop_sr_5", "start": 154, "end": 159, "dim": 5,
                  "source": "frozen K7-D-SR expert closed-loop navigation SR prior Q_SR (Small, Medium, Transformer-S, Transformer-M, Large), from fixed Dev-300 calibration",
                  "varies": False, "normalized": "raw [0,1] probability", "expert_quality": True, "predictor": False})
    else:
        r.append({"name": "expert_macro_f1_5", "start": 154, "end": 159, "dim": 5,
                  "source": "pool stage14r dev_macro_f1 quality (Small, Medium, TS, TM, Large)",
                  "varies": False, "normalized": "raw [0,1] F1", "expert_quality": True, "predictor": False})
    if variant == "K11-B":
        r.append({"name": "expert_closed_loop_sr_5_appended", "start": 159, "end": 164, "dim": 5,
                  "source": "frozen K7-D-SR expert closed-loop navigation SR prior Q_SR appended after original 159-d K10-A state",
                  "varies": False, "normalized": "raw [0,1] probability", "expert_quality": True, "predictor": False})
    return r


def load_pool_k11(version=POOL_VERSION, device="cuda", verify_sha=True):
    """Load the exact same frozen expert pool as pool17.load_pool, but stage
    checkpoints on CPU and call gc/empty_cache after each expert. This changes
    only host/GPU staging (reduces transient GPU peak); model classes, weights,
    SHAs, flops and quality are identical to pool17.load_pool."""
    import gc
    import torch
    from pool17 import POOL_CONFIGS, PoolSpec
    import pool17 as _p17
    if version not in POOL_CONFIGS:
        raise ValueError(f"unknown pool version {version!r}")
    cfg = json.loads((_p17.ROOT / POOL_CONFIGS[version]).read_text())
    from models import build_model
    models, flops, quality, ckpts, shas = {}, {}, {}, {}, {}
    for key, e in cfg["experts"].items():
        ck = _p17.REPO / e["checkpoint"]
        if not ck.exists():
            raise FileNotFoundError(ck)
        if verify_sha and e.get("sha256"):
            got = sha256_file(ck)
            if got != e["sha256"]:
                raise RuntimeError(f"{key}: sha mismatch {got} != {e['sha256']}")
            shas[key] = got
        if e["loader"] == "stage11_small_mec4":
            from model11_small import SmallMEC4
            m = SmallMEC4(**{k: v for k, v in e.get("kwargs", {}).items()})
        else:
            m = build_model(key)
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        m.load_state_dict(sd["model"])
        del sd
        m.to(device).eval()
        for prm in m.parameters():
            prm.requires_grad_(False)
        models[key] = m
        flops[key] = float(e["gflops"])
        quality[key] = e.get("dev_macro_f1")
        ckpts[key] = str(ck)
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return PoolSpec(version, models, flops, quality, ckpts, shas)


def load_tasks(split):
    if split == "dev300":
        raw = json.loads(DEV300_MANIFEST.read_text())
        tasks = list(raw["tasks"]); mpath = DEV300_MANIFEST
    elif split == "val_seen":
        raw = json.loads(VAL_SEEN_MANIFEST.read_text())
        tasks = [t for t in raw["tasks"] if t.get("split") == "val_seen"]
        mpath = VAL_SEEN_MANIFEST
    else:
        raise ValueError(split)
    return tasks, mpath, sha256_file(mpath)


def make_env(device):
    pool = load_pool_k11(POOL_VERSION, device)
    env_cfg = base.load_config(str(ENV_CONFIG_PATH))
    raw = json.loads(Path(NORM_FILE).read_text(encoding="utf-8"))["standardized"]
    norm = {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}
    env = kc.K2Env(base.build_deployment_by_map(), device, pool.models, norm, env_cfg,
                   flops_map=pool.flops, state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kc.PredictorCtx(device, pool)
    return pool, env_cfg, env, ctx
