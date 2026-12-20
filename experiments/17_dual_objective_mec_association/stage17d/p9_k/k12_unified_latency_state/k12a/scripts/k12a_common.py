#!/usr/bin/env python3
"""K12-A core: unified-latency 159-d DRL state with predictor-legacy branch.

State layout identical to K11-A (159 dims):
  [0:4]   UAV global (unchanged)
  [4:74]  10 MEC x 7: dx/500, dy/500, dist/500, comm/100, inf/25, e2e/100, coverage_available
          K12-A replaces comm/inf/e2e in this block with current Stage-17 values from
          env.candidate_table(): d_up_ms/100, d_inf_ms/25, d_coll_ms/100
  [74:77] energy features (unchanged)
  [77:87] candidate actual service latency / 400 (unchanged Stage17)
  [87:127] energy cost and masks (unchanged)
  [127] cumulative_coll_latency/10000, [128] reward.sr_base (unchanged)
  [129:149] J1A_M action probs, [149:153] J1BC_M agreement, [153] disagreement:
            computed on the LEGACY state129_predictor_legacy (exact K11-A input)
  [154:159] q_SR expert closed-loop SR prior (unchanged K11-A)

The predictor branch and DRL branch are constructed from the same env instant and
percept; only one predictor forward and no extra env/vision/expert work occurs.
"""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
K12A_ROOT = HERE.parent
K12_ROOT = K12A_ROOT.parent
P9K = K12_ROOT.parent
K11_ROOT = P9K / "k11_expert_quality_prior"
for _p in [str(HERE), str(K11_ROOT / "scripts"), str(K11_ROOT / "k11a_extension/scripts")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
import k11_common as k11c  # noqa: E402
import k_common as kc     # noqa: E402
import j0_common as jc    # noqa: E402
import train17c as base   # noqa: E402

REPO = k11c.REPO
ALGOS = ["dqn", "ddpg", "td3", "sac", "ppo"]
ALGO_DISPLAY = {"dqn": "DQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC", "ppo": "PPO"}
EPS = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
DEV_N = 300
VAL_N = 2498
EXPERT_ORDER = list(k11c.EXPERT_ORDER)
SERVER_RUN_ROOT = Path("/data/citynav_mec/runs/p9_k/k12/K12-A")
SERVER_LOG_DIR = Path("/data/citynav_mec/logs/p9_k12a")
K11_RUN_ROOT = k11c.SERVER_RUN_ROOT
K11_EXT_RUN_ROOT = Path("/data/citynav_mec/runs/p9_k/k11a_ext")
K10_RUN_ROOT = Path("/data/citynav_mec/runs/p9_k/k10/K10-A")
K11A_ROOT = K11_ROOT / "k11a_sr_replace"
K11_EXT_ROOT = K11_ROOT / "k11a_extension"
K11E_ROOT = K11_ROOT / "k11e_decision_diagnostics"
K11D_ROOT = K11_ROOT / "k11d_weight_sensitivity"
STATE_DIM = 159
VARIANT = "K12-A"
STATE_MECHANISM = ("K12-A unified latency state: base indices 7+7i (uplink/100), 8+7i (inference/25), "
                   "9+7i (actual service latency/100) use current Stage17 candidate_table values; predictor "
                   "features still computed from legacy K11-A state129; 159 dims/layout, q_SR and reward unchanged")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def now_bjt():
    return k11c.now_bjt()


def atomic_json(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, p)


def checkpoint_path(algo, ep):
    return SERVER_RUN_ROOT / f"D_{algo}" / f"stage_{int(ep)}.pt"



def unify_base74_from_table(legacy_base74, table):
    """Pure copy: replace only indices 7+7i (comm/100), 8+7i (inf/25), 9+7i (e2e/100)
    for each of 10 nodes using current candidate_table(). Never mutates input."""
    legacy = np.asarray(legacy_base74)
    if legacy.shape != (74,):
        raise ValueError(f"legacy base74 shape must (74,), got {legacy.shape}")
    if len(table) != 10:
        raise ValueError(f"expected 10 candidate rows, got {len(table)}")
    out = np.array(legacy, dtype=np.float32, copy=True)
    for i, row in enumerate(table):
        lat = row["latency"]
        b = 4 + 7 * i
        out[b + 3] = np.float32(float(lat["d_up_ms"]) / 100.0)
        out[b + 4] = np.float32(float(lat["d_inf_ms"]) / 25.0)
        out[b + 5] = np.float32(float(lat["d_coll_ms"]) / 100.0)
    return out


def build_state_k12a(env, env_cfg, reward, percept, ctx, q_sr, q_f1=None, return_meta_extra=False):
    """Build exact 159-d K12-A state.

    Predictor branch = exact legacy K11-A state129 (old Stage-16 comm/e2e fields).
    DRL branch = same s129[74:129] (energy/masks/cumulative/historySR) + modified
    base [0:74] where for each node i: comm=d_up/100, inf=d_inf/25, e2e=d_coll/100
    from the same env.candidate_table() used by env masks/execution/reward.
    """
    q_sr = np.asarray(q_sr, np.float32)
    if q_sr.shape != (5,):
        raise ValueError(f"q_sr shape must be (5,), got {q_sr.shape}")
    # predictor branch first (computed on legacy state129, exactly K11-A)
    s129_legacy, meta, probs, agree, dis = k11c._state129_and_predictions(
        env, env_cfg, reward, percept, ctx)
    s129_legacy = np.asarray(s129_legacy, np.float32).copy()
    # one pure candidate table read for the DRL branch (no env/vision/expert duplicate work)
    table = env.candidate_table()
    if len(table) != 10:
        raise RuntimeError(f"expected 10 candidate MEC rows, got {len(table)}")
    drl74 = unify_base74_from_table(s129_legacy[:74], table)
    d_coll = np.asarray([float(r["latency"]["d_coll_ms"]) for r in table], np.float64)
    d_up = np.asarray([float(r["latency"]["d_up_ms"]) for r in table], np.float64)
    d_inf = np.asarray([float(r["latency"]["d_inf_ms"]) for r in table], np.float64)
    v127_unified = np.concatenate([drl74, s129_legacy[74:127].copy()]).astype(np.float32)
    s129_drl = np.concatenate([v127_unified, s129_legacy[127:129].copy()]).astype(np.float32)
    if s129_drl.shape != (129,) or s129_legacy.shape != (129,):
        raise RuntimeError("K12-A state129 branch dim mismatch")
    base154 = np.concatenate([s129_drl, probs.astype(np.float32),
                              agree.astype(np.float32), np.asarray([dis], np.float32)]).astype(np.float32)
    if base154.shape != (154,):
        raise RuntimeError(f"base154 dim {base154.shape}")
    s = np.concatenate([base154, q_sr]).astype(np.float32)
    if s.shape != (STATE_DIM,):
        raise RuntimeError(f"K12-A state dim {s.shape} != 159")
    if not np.all(np.isfinite(s)):
        raise RuntimeError("K12-A state contains non-finite values")
    # Latency identity diagnostics on this constructed state
    idx_base_comm = np.asarray([4 + 7 * i + 3 for i in range(10)], np.int64)
    idx_base_inf = np.asarray([4 + 7 * i + 4 for i in range(10)], np.int64)
    idx_base_e2e = np.asarray([4 + 7 * i + 5 for i in range(10)], np.int64)
    lat77 = s[77:87].astype(np.float64) * 400.0
    base_e2e = s[idx_base_e2e].astype(np.float64) * 100.0
    base_comm = s[idx_base_comm].astype(np.float64) * 100.0
    base_inf = s[idx_base_inf].astype(np.float64) * 25.0
    err_base5_vs_table = np.abs(base_e2e - d_coll)
    err_77_vs_table = np.abs(lat77 - d_coll)
    err_base5_vs_77 = np.abs(base_e2e - lat77)
    err_comm = np.abs(base_comm - d_up)
    err_inf = np.abs(base_inf - d_inf)
    diag = {
        "latency_identity_max_abs_error_ms": float(max(err_base5_vs_table.max(), err_77_vs_table.max(), err_base5_vs_77.max())),
        "base5_vs_table_max_abs_error_ms": float(err_base5_vs_table.max()),
        "s77_vs_table_max_abs_error_ms": float(err_77_vs_table.max()),
        "base5_vs_s77_max_abs_error_ms": float(err_base5_vs_77.max()),
        "uplink_identity_max_abs_error_ms": float(err_comm.max()),
        "inference_identity_max_abs_error_ms": float(err_inf.max()),
        "candidate_d_coll_ms": d_coll.tolist(),
        "candidate_d_up_ms": d_up.tolist(),
        "candidate_d_inf_ms": d_inf.tolist(),
    }
    if return_meta_extra:
        extra = {
            "state129_predictor_legacy": s129_legacy,
            "state129_drl_unified": s129_drl,
            "predictor_probs": np.asarray(probs, np.float32),
            "predictor_agree": np.asarray(agree, np.float32),
            "predictor_disagree": float(dis),
            "q_sr": q_sr,
            "latency_diag": diag,
            "candidate_table": table,
        }
        return s, meta, extra
    return s, meta


def load_tasks(split):
    return k11c.load_tasks(split)


def make_env(device):
    pool = k11c.load_pool_k11(k11c.POOL_VERSION, device)
    env_cfg = base.load_config(str(k11c.ENV_CONFIG_PATH))
    raw = json.loads(Path(k11c.NORM_FILE).read_text(encoding="utf-8"))["standardized"]
    norm = {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}
    env = kc.K2Env(base.build_deployment_by_map(), device, pool.models, norm, env_cfg,
                   flops_map=pool.flops, state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kc.PredictorCtx(device, pool)
    return pool, env_cfg, env, ctx


def load_q_sr():
    qt = k11c.load_expert_quality_tables()
    return qt, np.asarray(qt["q_sr"], np.float32)
