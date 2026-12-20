#!/usr/bin/env python3
"""K11-A Extension shared definitions: paths, frozen references, exact RAGA rule."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXT_ROOT = HERE.parent
K11_EXT_PARENT = EXT_ROOT.parent  # k11_expert_quality_prior
K11_SCRIPTS = K11_EXT_PARENT / "scripts"
if str(K11_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(K11_SCRIPTS))
import k11_common as k11c  # noqa: E402

REPO = k11c.REPO
K11_ROOT = k11c.K11_ROOT
K10_ROOT = k11c.K10_ROOT
K10A_DIR = k11c.K10A_DIR
K11A_ROOT = K11_ROOT / "k11a_sr_replace"
K11D_ROOT = K11_ROOT / "k11d_weight_sensitivity"
SERVER_RUN_ROOT = Path("/data/citynav_mec/runs/p9_k/k11a_ext")
SERVER_LOG_DIR = Path("/data/citynav_mec/logs/p9_k11a_ext")
K11_RUN_ROOT = k11c.SERVER_RUN_ROOT  # historical /data/citynav_mec/runs/p9_k/k11
EPS = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
ALGOS5 = ["dqn", "ddpg", "td3", "sac", "ppo"]
ALGOS_NEW = ["sac", "td3"]
DEV_N = 300
VAL_N = 2498
RAGA_ALPHA = 0.1
RAGA_BETA = 0.9
RAGA_D_REF_MS = 400.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def now_bjt():
    return k11c.now_bjt()


def load_q_sr():
    qt = k11c.load_expert_quality_tables()
    return qt, np.asarray(qt["q_sr"], np.float32), {k: float(v) for k, v in zip(k11c.EXPERT_ORDER, qt["q_sr"])}


def raga_utility(q_raw, d_ms):
    return RAGA_ALPHA * float(q_raw) + RAGA_BETA * (1.0 - float(d_ms) / RAGA_D_REF_MS)


def choose_raga(rows, feas, prior_values):
    """RAGA exact rule: U=0.1*Q_m+0.9*(1-D_m/400), raw Q_SR probability and raw
    d_coll_ms; argmax with deterministic first feasible candidate on exact tie.
    Never uses history SR, task future success, or dynamic min-max normalization."""
    if not feas:
        return None, {"n_feasible": 0, "no_feasible": 1, "single_feasible": 0,
                      "tie_utility": 0, "mismatch_weighted01": 0,
                      "counterfactual_weighted01_action": None,
                      "chosen_model_type": None, "chosen_q_sr": None,
                      "chosen_d_coll_ms": None, "chosen_utility": None}
    q = np.asarray([float(prior_values[rows[i]["model_type"]]) for i in feas], float)
    d = np.asarray([float(rows[i]["latency"]["d_coll_ms"]) for i in feas], float)
    u = RAGA_ALPHA * q + RAGA_BETA * (1.0 - d / RAGA_D_REF_MS)
    k = int(u.argmax())
    a = int(feas[k])
    tie = int(np.sum(u == u.max()))
    w01, _wst = choose_weighted01_counterfactual(rows, feas, prior_values)
    return a, {
        "n_feasible": len(feas), "no_feasible": 0, "single_feasible": int(len(feas) == 1),
        "tie_utility": tie, "mismatch_weighted01": int(w01 != a) if w01 is not None else 0,
        "counterfactual_weighted01_action": w01,
        "chosen_model_type": rows[a]["model_type"],
        "chosen_q_sr": float(q[k]), "chosen_d_coll_ms": float(d[k]), "chosen_utility": float(u[k]),
    }


def choose_weighted01_counterfactual(rows, feas, prior_values):
    """Historical Weighted01 rule (dynamic min-max normalization inside current
    feasible set, 0.1*q_norm+0.9*(1-d_norm), argmax first feasible tie) evaluated
    on exactly the same candidate table state; used only as a counterfactual."""
    if not feas:
        return None, {"n_feasible": 0, "no_feasible": 1}
    q = np.asarray([float(prior_values[rows[i]["model_type"]]) for i in feas], float)
    d = np.asarray([float(rows[i]["latency"]["d_coll_ms"]) for i in feas], float)
    qn = ((q - q.min()) / (q.max() - q.min())) if q.max() > q.min() else np.zeros_like(q)
    dn = ((d - d.min()) / (d.max() - d.min())) if d.max() > d.min() else np.zeros_like(d)
    u = 0.1 * qn + 0.9 * (1.0 - dn)
    a = int(feas[int(u.argmax())])
    return a, {"n_feasible": len(feas), "no_feasible": 0, "chosen_action": a}
