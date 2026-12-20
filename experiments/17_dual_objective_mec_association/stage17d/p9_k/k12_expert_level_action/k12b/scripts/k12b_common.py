#!/usr/bin/env python3
"""K12-B core: 5-dim expert-level DRL action space with deterministic minimum-latency
feasible MEC execution inside the selected expert; 159-d K12-A unified-latency state
constructed from a single current environment candidate_table snapshot.

Action mapping (verified dynamically from env candidate_table model_type):
  0 -> small, 1 -> medium, 2 -> ts, 3 -> tm, 4 -> large (k_common.TYPES order)
For expert m at step t: F_{m,t} = {j in F_t : model_type(j)=m}; mask[m]=1 iff nonempty;
selected MEC = argmin_{(d_coll_ms, node_index)} over F_{m,t} (exact float latency, lower
node id deterministic tie-break). State layout identical to K12-A (159 dims)."""
from __future__ import annotations
import hashlib, json, math, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
K12B_ROOT = HERE.parent
K12B_PARENT = K12B_ROOT.parent
P9K = K12B_PARENT.parent
K12A_SCRIPTS = P9K / "k12_unified_latency_state/k12a/scripts"
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
if str(K12A_SCRIPTS) not in sys.path: sys.path.insert(0, str(K12A_SCRIPTS))
import k12a_common as k12a  # noqa: E402
import k11_common as k11c    # noqa: E402
import k_common as kc       # noqa: E402
import j0_common as jc      # noqa: E402
import train17c as base     # noqa: E402
import state17 as state17_mod  # noqa: E402
from k10_common import K10Reward, K10Replay, K10NStep, buffer_add_transition_k10, \
    K10_ALPHA, K10_BETA, ref_k10a, ref_k9a, ref_k9c, D_REF_MS, sr_estimate  # noqa: E402
from k10_ext_common import K10PpoBuffer, buffer_add_transition_k10_ext  # noqa: E402
from nets17 import QNet17, ActorCritic17  # noqa: E402
import torch  # noqa: E402

REPO = k12a.REPO
ALGOS = ["dqn", "ddpg", "td3", "sac", "ppo"]
ALGO_DISPLAY = {"dqn": "DQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC", "ppo": "PPO"}
EXPERT_ORDER = ["small", "medium", "ts", "tm", "large"]
EXPERT_DISPLAY = {"small": "Small", "medium": "Medium", "ts": "Transformer-S", "tm": "Transformer-M", "large": "Large"}
ACTION_MAP = {i: e for i, e in enumerate(EXPERT_ORDER)}
N_ACT = 5
EPS = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
DEV_N = 300
VAL_N = 2498
DEV_N300 = DEV_N
VAL_N2498 = VAL_N
STATE_DIM = 159
VARIANT = "K12-B"
SERVER_RUN_ROOT = Path("/data/citynav_mec/runs/p9_k/k12/K12-B")
SERVER_LOG_DIR = Path("/data/citynav_mec/logs/p9_k12b")
K10_RUN_ROOT = Path("/data/citynav_mec/runs/p9_k/k10/K10-A")
K11_ROOT = k11c.K11_ROOT
K12A_ROOT = k12a.K12A_ROOT
K11A_ROOT = k12a.K11A_ROOT
K11_EXT_ROOT = k12a.K11_EXT_ROOT
K11E_ROOT = k12a.K11E_ROOT
K11D_ROOT = k12a.K11D_ROOT
# Tolerance for deterministic min-latency mapping verification / regret logging
SAME_EXPERT_TIE_TOL_MS = 1e-9
STATE_MECHANISM = ("K12-B: 159-d K12-A unified-latency state unchanged; action space 5 expert types "
                   "(small, medium, ts, tm, large); expert feasibility mask from dynamic env deployment; "
                   "executed MEC = argmin(d_coll_ms, lower node index) among feasible MEC nodes of chosen expert; "
                   "K10-A reward unchanged")


def now_bjt():
    return k12a.now_bjt()


def sha256_file(path):
    return k12a.sha256_file(path)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def checkpoint_path(algo, ep):
    return SERVER_RUN_ROOT / f"D_{algo}" / f"stage_{int(ep)}.pt"


def load_tasks(split):
    return k11c.load_tasks(split)


def make_env(device):
    pool, env_cfg, env, ctx = k12a.make_env(device)
    return pool, env_cfg, env, ctx


def load_q_sr():
    return k12a.load_q_sr()


def compute_expert_mapping(table):
    """Derive action mask (5), min feasible latency & selected MEC from one snapshot table.
    No assumption about fixed node IDs; uses row['model_type'] and row['feasible']."""
    if len(table) != 10:
        raise ValueError(f"K12-B expects 10 MEC rows, got {len(table)}")
    types = []
    feasible = np.zeros(10, bool)
    lat = np.zeros(10, np.float64)
    for i, r in enumerate(table):
        mt = str(r.get("model_type"))
        if mt not in EXPERT_ORDER:
            raise ValueError(f"unknown MEC expert/model_type {mt!r} at node {i}")
        types.append(mt)
        feasible[i] = bool(r.get("feasible"))
        lat[i] = float(r["latency"]["d_coll_ms"])
    mask5 = np.zeros(5, np.float32)
    to_mec = np.full(5, -1, np.int64)
    min_lat = np.full(5, np.nan, np.float64)
    expert_nodes = {e: [] for e in EXPERT_ORDER}
    for i, mt in enumerate(types):
        expert_nodes[mt].append(i)
    for m, e in enumerate(EXPERT_ORDER):
        nodes = [j for j in expert_nodes[e] if feasible[j]]
        if nodes:
            mask5[m] = 1.0
            jmin = min(nodes, key=lambda j: (float(lat[j]), int(j)))
            to_mec[m] = int(jmin)
            min_lat[m] = float(lat[jmin])
    return {"model_types": types, "feasible_mec_mask": feasible, "candidate_latency_ms": lat,
            "expert_nodes": expert_nodes, "feasible_expert_mask": mask5,
            "expert_to_mec": to_mec, "expert_min_latency_ms": min_lat}


def build_state_k12b(env, env_cfg, reward, percept, ctx, q_sr, return_meta_extra=False):
    """Single-snapshot construction of K12-B state and expert action metadata.
    Returns (s, meta) with s identical to K12-A state on the same env/percept.
    meta includes K12-A fields plus K12-B expert mask/mapping."""
    q_sr = np.asarray(q_sr, np.float32)
    if q_sr.shape != (5,):
        raise ValueError(f"q_sr shape must be (5,), got {q_sr.shape}")
    # ONE candidate_table snapshot for masks, state, expert mapping, and execution map
    table = env.candidate_table()
    if len(table) != 10:
        raise RuntimeError(f"expected 10 candidate MEC rows, got {len(table)}")
    mapping = compute_expert_mapping(table)
    model_types = mapping["model_types"]
    feasible_mec = mapping["feasible_mec_mask"]
    d_coll = mapping["candidate_latency_ms"]
    d_up = np.asarray([float(r["latency"]["d_up_ms"]) for r in table], np.float64)
    d_inf = np.asarray([float(r["latency"]["d_inf_ms"]) for r in table], np.float64)
    # Same dtypes/order as state17.build_state17 + env.masks() so legacy state129 is
    # bit-identical to K12-A / K11-A predictor branch while reading ONE table snapshot.
    d_coll32 = np.asarray([float(r["latency"]["d_coll_ms"]) for r in table], np.float32)
    d_cov = np.asarray([bool(r["coverage_valid"]) for r in table], np.float32)
    d_dead = np.asarray([bool(r["deadline_valid"]) for r in table], np.float32)
    d_feas = np.asarray([bool(r["feasible"]) for r in table], np.float32)
    d_energy_cost = np.asarray([float(r["service_energy_j"]) for r in table], np.float32)
    # legacy base74 exactly as train16.state_features(env) (uses env.metrics() old Stage-16 comm/e2e)
    base74, cov_mask_legacy = state17_mod.state_features(env)
    base74 = np.asarray(base74, np.float32).copy()
    remaining = float(env.remaining_energy_j); cumulative = float(env.cumulative_energy_j)
    extra127 = np.concatenate([
        np.asarray([remaining / max(env_cfg.initial_energy_j, 1e-9),
                    cumulative / max(env_cfg.task_energy_budget_j, 1e-9),
                    remaining / 1e5], np.float32),
        d_coll32 / max(env_cfg.d_max_ms, 1e-9),
        d_energy_cost / max(env_cfg.task_energy_budget_j, 1e-9),
        d_dead,
        d_cov,
        d_feas,
    ]).astype(np.float32)
    v127_legacy = np.concatenate([base74, extra127]).astype(np.float32)
    if v127_legacy.shape != (127,):
        raise RuntimeError(f"legacy v127 dim {v127_legacy.shape}")
    # predictor branch: legacy state129 -> frozen J1A_M / J1BC_M exactly once
    s129_legacy = np.concatenate([v127_legacy, np.asarray([cumulative / 10000.0, reward.sr_base], np.float32)]).astype(np.float32)
    feat = jc.extract_features(env, percept, s129_legacy)
    x = ctx.featurize(feat)
    probs, agree, dis = ctx.predict(x)
    # DRL branch: unified base74 only (indices 7+7i,8+7i,9+7i per node), same as K12-A
    drl74 = k12a.unify_base74_from_table(base74, table)
    v127_drl = np.concatenate([drl74, v127_legacy[74:127].copy()]).astype(np.float32)
    s129_drl = np.concatenate([v127_drl, s129_legacy[127:129].copy()]).astype(np.float32)
    base154 = np.concatenate([s129_drl, probs.astype(np.float32), agree.astype(np.float32),
                              np.asarray([dis], np.float32)]).astype(np.float32)
    s = np.concatenate([base154, q_sr]).astype(np.float32)
    if s.shape != (STATE_DIM,):
        raise RuntimeError(f"K12-B state dim {s.shape} != 159")
    if not np.all(np.isfinite(s)):
        raise RuntimeError("K12-B state contains non-finite values")
    meta = {
        "coverage_mask": cov_mask_legacy,
        "coverage_valid_mask": d_cov,
        "deadline_valid_mask": d_dead,
        "feasible_mec_mask": feasible_mec.astype(np.float32),  # actual 10-MEC feasibility
        "candidate_service_latency_ms": d_coll.astype(np.float32),
        "candidate_energy_cost_j": d_energy_cost,
        "remaining_energy_j": remaining,
        "cumulative_energy_j": cumulative,
        # K12-B expert action metadata
        "feasible_expert_mask": mapping["feasible_expert_mask"],
        "expert_to_mec": mapping["expert_to_mec"],
        "expert_min_latency_ms": mapping["expert_min_latency_ms"],
        "model_types": model_types,
        "expert_nodes": mapping["expert_nodes"],
        "expert_mask_feasible_count": int(mapping["feasible_expert_mask"].sum()),
    }
    if return_meta_extra:
        extra = {"state129_predictor_legacy": s129_legacy, "state129_drl_unified": s129_drl,
                 "predictor_probs": np.asarray(probs, np.float32), "predictor_agree": np.asarray(agree, np.float32),
                 "predictor_disagree": float(dis), "q_sr": q_sr, "table": table,
                 "expert_mapping": mapping, "q_f1_unused": True}
        return s, meta, extra
    return s, meta


def make_agents_k12b(algo, device, cfg, dim=STATE_DIM):
    """Exact K11/K12-A network structure (hidden, activations, optimizer, lr) with output n_act=5."""
    hidden = int(cfg["hidden"]); lr = float(cfg["lr_actor"]); n_act = N_ACT
    if algo == "dqn":
        q = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        qt = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        qt.load_state_dict(q.state_dict())
        ag = {"q": q, "qt": qt, "opt": torch.optim.Adam(q.parameters(), lr=float(cfg["lr_dqn"]))}
    elif algo == "ppo":
        ac = ActorCritic17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        ag = {"ac": ac, "opt": torch.optim.Adam(ac.parameters(), lr=lr)}
    elif algo == "td3":
        q1 = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        q2 = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        q1t = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        q2t = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        pi = ActorCritic17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        pit = ActorCritic17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        pit.load_state_dict(pi.state_dict())
        ag = {"q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t, "pi": pi, "pit": pit,
              "opt_q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr),
              "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr)}
    elif algo == "ddpg":
        q = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        qt = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        qt.load_state_dict(q.state_dict())
        pi = ActorCritic17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        pit = ActorCritic17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        pit.load_state_dict(pi.state_dict())
        ag = {"q": q, "qt": qt, "pi": pi, "pit": pit,
              "opt_q": torch.optim.Adam(q.parameters(), lr=lr),
              "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr)}
    elif algo == "sac":
        q1 = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        q2 = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        q1t = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        q2t = QNet17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        ac = ActorCritic17(state_dim=dim, hidden=hidden, n_act=n_act).to(device)
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        ag = {"q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t, "ac": ac, "log_alpha": log_alpha,
              "opt_q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr),
              "opt_pi": torch.optim.Adam(ac.parameters(), lr=lr),
              "opt_alpha": torch.optim.Adam([log_alpha], lr=lr),
              "target_entropy": -0.5 * math.log(n_act)}
    else:
        raise ValueError(algo)
    ag["critic_updates"] = 0
    if algo == "sac":
        with torch.no_grad():
            ag["log_alpha"].fill_(math.log(cfg["sac_alpha_init"]))
        ag.pop("target_entropy", None)
    return ag


def choose_mec_for_expert(meta, expert_action):
    """Deterministic mapping from chosen expert action id to executed MEC node id."""
    if expert_action is None:
        return None
    a = int(expert_action)
    if a < 0 or a >= N_ACT:
        raise RuntimeError(f"invalid expert action {a}")
    mask = np.asarray(meta["feasible_expert_mask"], np.float32)
    if mask[a] <= 0.5:
        raise RuntimeError(f"infeasible expert action {a} ({EXPERT_ORDER[a]})")
    mec = int(meta["expert_to_mec"][a])
    fm = np.asarray(meta["feasible_mec_mask"], np.float32)
    if mec < 0 or mec >= 10 or fm[mec] <= 0.5:
        raise RuntimeError(f"expert {a} maps to infeasible MEC {mec}")
    if meta["model_types"][mec] != EXPERT_ORDER[a]:
        raise RuntimeError(f"expert/MEC model_type mismatch: expert={EXPERT_ORDER[a]} mec={mec} type={meta['model_types'][mec]}")
    return mec


class K12BDiagnostics:
    """Shared per-episode/per-task diagnostics tracker for training and eval."""
    def __init__(self, tol=SAME_EXPERT_TIE_TOL_MS):
        self.tol = float(tol)
        self.decision_steps = 0
        self.feasible_service_steps = 0
        self.expert_action_counts = np.zeros(5, np.int64)
        self.expert_feasible_counts = np.zeros(5, np.int64)
        self.all5_feasible_steps = 0
        self.all5_expert_action_counts = np.zeros(5, np.int64)
        self.executed_mec_counts = np.zeros(10, np.int64)
        self.mec_feasible_counts = np.zeros(10, np.int64)
        self.same_expert_comparable_steps = 0
        self.same_expert_min_selections = 0
        self.same_expert_slower_selections = 0
        self.same_expert_regret_sum_ms = 0.0
        self.same_expert_regret_max_ms = 0.0
        self.same_expert_regrets = []
        self.mapping_mismatch_count = 0
        self.infeasible_selection_count = 0
        self.chosen_latency_sum_ms = 0.0
        self.expert_min_latency_sum_ms = 0.0
        self.state_max_err = 0.0
        self.state_err_sum = 0.0
        self.state_err_n = 0
        self.state_steps = 0
        self.state_min_node_ok = 0
        self.state_rev_pairs = 0
        self.state_pairs = 0
        self.state_anomaly_steps = 0
        self.idxs = np.arange(10, dtype=np.int64)

    def pre_step(self, s, meta):
        self.decision_steps += 1
        svec = np.asarray(s, dtype=np.float64)
        lat = np.asarray(meta["candidate_service_latency_ms"], dtype=np.float64)
        base5 = svec[9 + 7 * self.idxs] * 100.0
        s77 = svec[77:87] * 400.0
        err_a = np.abs(base5 - lat); err_b = np.abs(s77 - lat); err_c = np.abs(base5 - s77)
        e_now = float(max(err_a.max(), err_b.max(), err_c.max()))
        if e_now > self.state_max_err: self.state_max_err = e_now
        self.state_err_sum += float(err_a.sum() + err_b.sum() + err_c.sum()); self.state_err_n += 30
        self.state_steps += 1
        if e_now > 1e-3: self.state_anomaly_steps += 1
        if set(np.where(lat <= lat.min() + 1e-4)[0].tolist()) & set(np.where(base5 <= base5.min() + 1e-4)[0].tolist()):
            self.state_min_node_ok += 1
        for ii in range(10):
            for jj in range(ii + 1, 10):
                d0 = base5[ii] - base5[jj]; d1 = lat[ii] - lat[jj]
                if abs(d0) < 1e-12 or abs(d1) < 1e-12: continue
                self.state_pairs += 1
                if (d0 > 0) != (d1 > 0): self.state_rev_pairs += 1
        fm5 = np.asarray(meta["feasible_expert_mask"], np.float32) > 0.5
        fm10 = np.asarray(meta["feasible_mec_mask"], np.float32) > 0.5
        self.expert_feasible_counts += fm5.astype(np.int64)
        self.mec_feasible_counts += fm10.astype(np.int64)
        if bool(fm5.all()): self.all5_feasible_steps += 1
        if bool(fm10.any()): self.feasible_service_steps += 1

    def post_action(self, meta, a):
        a = int(a)
        fm5 = np.asarray(meta["feasible_expert_mask"], np.float32) > 0.5
        fm10 = np.asarray(meta["feasible_mec_mask"], np.float32) > 0.5
        if a < 0 or a >= 5 or not bool(fm5[a]):
            self.infeasible_selection_count += 1
            raise RuntimeError(f"K12-B infeasible expert action {a}")
        self.expert_action_counts[a] += 1
        if bool(fm5.all()): self.all5_expert_action_counts[a] += 1
        e = EXPERT_ORDER[a]; types = meta["model_types"]; lat = np.asarray(meta["candidate_service_latency_ms"], dtype=np.float64)
        mec = int(meta["expert_to_mec"][a])
        if mec < 0 or mec >= 10 or not bool(fm10[mec]) or types[mec] != e:
            self.mapping_mismatch_count += 1
            raise RuntimeError(f"K12-B mapping mismatch expert={e} mec={mec}")
        self.executed_mec_counts[mec] += 1
        nodes = [j for j in range(10) if bool(fm10[j]) and types[j] == e]
        if mec not in nodes:
            self.mapping_mismatch_count += 1; raise RuntimeError("selected MEC not in chosen expert feasible set")
        minlat = min(float(lat[j]) for j in nodes)
        chosen = float(lat[mec]); regret = chosen - minlat
        if regret < 0 and abs(regret) < 1e-7: regret = 0.0
        self.chosen_latency_sum_ms += chosen; self.expert_min_latency_sum_ms += minlat
        if len(nodes) >= 2:
            self.same_expert_comparable_steps += 1
            if chosen <= minlat + self.tol:
                self.same_expert_min_selections += 1
            else:
                self.same_expert_slower_selections += 1
            rg = max(0.0, regret)
            self.same_expert_regret_sum_ms += rg
            self.same_expert_regrets.append(float(rg))
            if rg > self.same_expert_regret_max_ms: self.same_expert_regret_max_ms = rg

    def summary(self):
        comp = self.same_expert_comparable_steps
        H = 0.0; tot = int(self.expert_action_counts.sum())
        if tot > 0:
            p = self.expert_action_counts[self.expert_action_counts > 0] / tot
            H = float(-(p * np.log(p)).sum())
        Hn = H / math.log(5.0) if tot > 0 else 0.0
        return {
            "decision_steps": int(self.decision_steps),
            "expert_action_counts": {EXPERT_ORDER[i]: int(self.expert_action_counts[i]) for i in range(5)},
            "expert_action_counts_list": self.expert_action_counts.astype(int).tolist(),
            "expert_feasible_step_counts": {EXPERT_ORDER[i]: int(self.expert_feasible_counts[i]) for i in range(5)},
            "expert_feasible_step_counts_list": self.expert_feasible_counts.astype(int).tolist(),
            "all5_feasible_steps": int(self.all5_feasible_steps),
            "all5_expert_action_counts": {EXPERT_ORDER[i]: int(self.all5_expert_action_counts[i]) for i in range(5)},
            "all5_expert_action_counts_list": self.all5_expert_action_counts.astype(int).tolist(),
            "executed_mec_counts": self.executed_mec_counts.astype(int).tolist(),
            "mec_feasible_step_counts": self.mec_feasible_counts.astype(int).tolist(),
            "expert_action_entropy": H, "expert_action_entropy_norm": Hn,
            "expert_effective_actions": float(math.exp(H)) if tot > 0 else 0.0,
            "expert_action_HHI": float(((self.expert_action_counts / tot) ** 2).sum()) if tot > 0 else None,
            "same_expert_comparable_steps": int(comp),
            "same_expert_min_latency_selections": int(self.same_expert_min_selections),
            "same_expert_slower_selections": int(self.same_expert_slower_selections),
            "same_expert_min_selection_rate": (float(self.same_expert_min_selections / comp) if comp > 0 else None),
            "same_expert_regret_sum_ms": float(self.same_expert_regret_sum_ms),
            "same_expert_regret_mean_ms": (float(self.same_expert_regret_sum_ms / comp) if comp > 0 else None),
            "same_expert_regret_max_ms": float(self.same_expert_regret_max_ms),
            "same_expert_regret_values_ms": self.same_expert_regrets,
            "mapping_mismatch_count": int(self.mapping_mismatch_count),
            "infeasible_selection_count": int(self.infeasible_selection_count),
            "chosen_latency_mean_ms": (float(self.chosen_latency_sum_ms / tot) if tot > 0 else None),
            "expert_min_latency_mean_ms": (float(self.expert_min_latency_sum_ms / tot) if tot > 0 else None),
            "state_latency_identity_max_error_ms": float(self.state_max_err),
            "state_latency_identity_mean_error_ms": (float(self.state_err_sum / self.state_err_n) if self.state_err_n > 0 else None),
            "state_min_node_agreement_rate": (float(self.state_min_node_ok / self.state_steps) if self.state_steps > 0 else None),
            "state_pairwise_reversal_rate": (float(self.state_rev_pairs / self.state_pairs) if self.state_pairs > 0 else None),
            "state_latency_anomaly_steps": int(self.state_anomaly_steps),
        }


def buffer_add_transition_k12b(algo, s, m, a, delay_ms, r_latency, terminal_comp, success_term,
                               terminal, s2, m2, reward, d_cum_ms, n_service, denominator,
                               nstep=None, replay=None, ppo_buf=None, logp=None, val=None):
    if algo in ("dqn", "ddpg", "sac"):
        buffer_add_transition_k10(algo, s, m, a, delay_ms, r_latency, terminal_comp, success_term,
                                  terminal, s2, m2, reward, d_cum_ms, n_service, denominator,
                                  nstep=nstep, replay=replay)
    elif algo in ("td3", "ppo"):
        buffer_add_transition_k10_ext(algo, s, m, a, delay_ms, r_latency, terminal_comp, success_term,
                                      terminal, s2, m2, reward, d_cum_ms, n_service, denominator,
                                      replay=replay, ppo_buf=ppo_buf, logp=logp, val=val)
    else:
        raise ValueError(algo)


def next_state_has_feasible_k12b(meta):
    return bool(np.any(np.asarray(meta["feasible_expert_mask"], np.float32) > 0.5))


def run_episode_k12b(env, reward, algo, s, meta, percept, agent_fn, next_state_fn,
                     on_transition=None, nstep=None, replay=None, ppo_buf=None):
    """K12-B episode loop: identical K10-A reward/step semantics as K12-A; action is
    5-dim expert id; env.step receives deterministic min-latency feasible MEC node."""
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0; terminal_events = 0; term_nonzero_events = 0
    regret = []; mins = []; feas_counts = []; cov_counts = []
    buf_reward_sum = 0.0; n_transitions = 0; n_buffer_terminal = 0
    no_feasible_initial = False; no_feasible_after_action = False; no_feasible_events = 0
    per_step_latency_sum = 0.0; n_service_events = 0
    denom = float(reward.latency_denominator_ms)
    while True:
        fm5 = np.asarray(meta["feasible_expert_mask"], np.float32) > 0.5
        fm10 = np.asarray(meta["feasible_mec_mask"], np.float32) > 0.5
        if bool(fm5.any()) != bool(fm10.any()):
            raise RuntimeError("K12-B expert mask emptiness differs from MEC feasible emptiness")
        feas_counts.append(int(fm10.sum())); cov_counts.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
        a, logp, val = agent_fn(s, meta)
        if a is None:
            if bool(fm5.any()):
                raise RuntimeError("K12-B agent returned None with feasible experts")
            t_before = int(env.completed_inference_count); d_before = float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms); n_svc = int(env.completed_inference_count)
            if n_svc != t_before: raise RuntimeError("env completed_inference_count changed on None step")
            r, rl, term, c_new = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            if term > 0: term_nonzero_events += 1
            d_step = max(new_d - d_before, 0.0); per_step_latency_sum += d_step
            if n_transitions == 0: no_feasible_initial = True
            else: no_feasible_after_action = True
            no_feasible_events += 1
            break
        a = int(a)
        mec = choose_mec_for_expert(meta, a)
        # diagnostics stats arrays are recorded by agent_fn wrapper; here minimal global stats
        lat = np.asarray(meta["expert_min_latency_ms"], np.float64)
        if bool(fm5[a]): mins.append(float(lat[a]))
        if bool(fm10.any()):
            lat10 = np.asarray(meta["candidate_service_latency_ms"], np.float64)
            mn = float(lat10[fm10].min()); regret.append(float(lat10[mec] - mn))
        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        _, done_env, _ = env.step(mec)
        new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError(f"valid MEC action did not increment completed_inference_count by 1: {prev_t}->{new_t}")
        d_step = max(new_d - prev_d, 0.0); per_step_latency_sum += d_step; n_service_events += 1
        r, rl, term, c_new = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        m5 = np.asarray(meta["feasible_expert_mask"], np.float32)
        if done_env:
            terminal_events += 1
            if term > 0: term_nonzero_events += 1
            success = bool(env.success); succ_term = 1 if success else 0
            s2 = np.zeros_like(s); m2 = np.zeros(5, np.float32)
            buffer_add_transition_k12b(algo, s, m5, a, d_step, rl, term, succ_term, True, s2, m2, r, new_d, new_t, denom,
                                       nstep=nstep, replay=replay, ppo_buf=ppo_buf, logp=logp, val=val)
            buf_reward_sum += r; n_transitions += 1; n_buffer_terminal += 1
            if on_transition is not None: on_transition()
            break
        env.clear_cache(); percept2 = env.perceive(); s2, meta2 = next_state_fn(env, percept2)
        if s2.shape != (STATE_DIM,): raise RuntimeError("K12-B next state dim mismatch")
        m2 = np.asarray(meta2["feasible_expert_mask"], np.float32)
        if not next_state_has_feasible_k12b(meta2):
            prev_d2 = float(env.cumulative_coll_latency_ms); prev_t2 = int(env.completed_inference_count)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms); n2 = int(env.completed_inference_count)
            if n2 != prev_t2: raise RuntimeError("env completed_inference_count changed on no-feasible None step")
            r2, rl2, term2, c2 = reward.step(new_d2, n2, True, bool(env.success))
            ep_r += r2; r_lat_sum += rl2; term_sum += term2; terminal_events += 1
            if term2 > 0: term_nonzero_events += 1
            d_step2 = max(new_d2 - prev_d2, 0.0); per_step_latency_sum += d_step2
            success = bool(env.success); succ_term = 1 if success else 0
            r_trans = r + r2; rl_trans = rl + rl2; term_trans = term + term2
            s2_t = np.zeros_like(s); m2_t = np.zeros(5, np.float32)
            buffer_add_transition_k12b(algo, s, m5, a, d_step + d_step2, rl_trans, term_trans, succ_term, True,
                                       s2_t, m2_t, r_trans, new_d2, n2, denom, nstep=nstep, replay=replay,
                                       ppo_buf=ppo_buf, logp=logp, val=val)
            buf_reward_sum += r_trans; n_transitions += 1; n_buffer_terminal += 1
            no_feasible_after_action = True; no_feasible_events += 1
            if on_transition is not None: on_transition()
            break
        buffer_add_transition_k12b(algo, s, m5, a, d_step, rl, 0.0, 0, False, s2, m2, r, new_d, new_t, denom,
                                   nstep=nstep, replay=replay, ppo_buf=ppo_buf, logp=logp, val=val)
        buf_reward_sum += r; n_transitions += 1
        if on_transition is not None: on_transition()
        s, meta, percept = s2, meta2, percept2
    return {"ep_r": float(ep_r), "r_lat_sum": float(r_lat_sum), "terminal_reward_sum": float(term_sum),
            "terminal_events": int(terminal_events), "terminal_nonzero_events": int(term_nonzero_events),
            "per_step_latency_sum": float(per_step_latency_sum), "n_service_events": int(n_service_events),
            "regret": regret, "mins": mins, "feas_counts": feas_counts, "cov_counts": cov_counts,
            "buffered_reward_sum": float(buf_reward_sum), "n_transitions": int(n_transitions),
            "n_buffer_terminal": int(n_buffer_terminal), "no_feasible_initial": bool(no_feasible_initial),
            "no_feasible_after_action": bool(no_feasible_after_action), "no_feasible_events": int(no_feasible_events)}
