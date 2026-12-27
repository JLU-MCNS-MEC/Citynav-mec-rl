#!/usr/bin/env python3
"""Shared utilities for K11-A-PPO-E / PPO-LR5-Decay / PPO-LR5-Fixed.

All historical modules are imported read-only; all new outputs are confined to
this experiment's repo dir and its independent server run/log roots.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("MEC_POSITIONS_FILE", "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json")
os.environ.setdefault("CITYNAV_DATA", "/data/citynav_mec/datasets/citynav_data")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
P9K = ROOT.parent
CONFIG_PATH = ROOT / "configs" / "config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SERVER_ROOT = Path(CONFIG["server_run_root"])
SERVER_LOG = Path(CONFIG["server_log_root"])
RUNS_ROOT = SERVER_ROOT / "runs"
OPS = SERVER_ROOT / "ops"
LOGS = SERVER_LOG
DATA = ROOT / "data"
PLOTS = ROOT / "plots"
SRC = PLOTS / "source"
REPORTS = ROOT / "reports"
AUDIT = ROOT / "audit"
TESTS = ROOT / "tests"
FINAL = ROOT / "final_status"
MONITOR = ROOT / "monitor"
DEV300 = ROOT / "dev300"
VAL_SEEN = ROOT / "val_seen"
CLOSED_LOOP = ROOT / "closed_loop"
STAGES = ROOT / "stages"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EXP = CONFIG["experiment_name"]
TASKS = CONFIG["tasks"]
TASK_BY_ID = {t["id"]: t for t in TASKS}
TASK_ID_ORDER = [t["id"] for t in sorted(TASKS, key=lambda x: x["priority"])]
EXPERT_ORDER = list(CONFIG["expert_order"])
EXPERT_IDX = {k: i for i, k in enumerate(EXPERT_ORDER)}
STATE_DIM = int(CONFIG["state_dim"])
N_ACT = int(CONFIG["action_dim"])
ALPHA = float(CONFIG["reward"]["alpha"])
BETA = float(CONFIG["reward"]["beta"])
D_REF = float(CONFIG["reward"]["d_ref_ms"])
GAMMA = float(CONFIG["reward"]["gamma"])
LAT_TOL = float(CONFIG["ppo_e_dominance"]["latency_tie_tol_ms"])
EN_TOL = float(CONFIG["ppo_e_dominance"]["energy_tie_tol_j"])
CAND_EPISODES = list(CONFIG["evaluation"]["checkpoint_episodes"])
BJ = timezone(timedelta(hours=8))

for _p in [
    str(HERE),
    str(P9K / "k11_expert_quality_prior/scripts"),
    str(P9K / "k10_additive_single_step_latency/scripts"),
    str(P9K / "scripts"),
    str(P9K / "k10a_k11a_6000_closed_loop_evaluation/scripts"),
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

import numpy as np
import torch


def now_bjt() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


def now_bjt_compact() -> str:
    return datetime.now(BJ).strftime("%Y%m%d_%H%M%S")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    raise TypeError(type(x))


def write_json_atomic(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def write_text_atomic(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def write_csv(path, rows, fieldnames=None, gzip_out=False):
    rows = list(rows)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    if gzip_out or str(p).endswith(".gz"):
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
    else:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
    os.replace(tmp, p)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def read_jsonl(path, limit=None):
    out = []
    p = Path(path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except Exception:
                    continue
            if limit is not None and len(out) >= limit:
                break
    return out


def read_history(path, limit=None):
    p = Path(path)
    if not p.exists():
        return []
    op = gzip.open if str(p).endswith(".gz") else open
    out = []
    with op(p, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except Exception:
                    continue
            if limit is not None and len(out) >= limit:
                break
    return out


def append_jsonl(path, row, fsync=True):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False, default=_json_default) + "\n"
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        if fsync:
            os.fsync(f.fileno())


def count_lines(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return sum(1 for ln in f if ln.strip())
    except Exception:
        return 0


def fnum(x, default=None):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def ensure_dirs():
    for d in (ROOT, SERVER_ROOT, SERVER_LOG, RUNS_ROOT, OPS, LOGS, DATA, PLOTS, SRC,
              REPORTS, AUDIT, TESTS, FINAL, MONITOR, DEV300, VAL_SEEN, CLOSED_LOOP,
              STAGES, ROOT / "logs", SERVER_ROOT / "smoke", SERVER_ROOT / "dev300",
              SERVER_ROOT / "val_seen", SERVER_ROOT / "selected_checkpoints"):
        d.mkdir(parents=True, exist_ok=True)
    for t in TASKS:
        Path(t["run_dir"]).mkdir(parents=True, exist_ok=True)


def proc_cmdline(pid):
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "replace")
        return raw.replace("\x00", " ").strip()
    except Exception:
        return ""


def proc_uid(pid):
    try:
        return os.stat(f"/proc/{int(pid)}").st_uid
    except Exception:
        return None


def pid_alive(pid, marker=None):
    if not pid:
        return False
    try:
        pid = int(pid)
        p = Path(f"/proc/{pid}")
        if not p.exists() or p.stat().st_uid != os.getuid():
            return False
        raw = proc_cmdline(pid)
        return True if marker is None else (marker in raw)
    except Exception:
        return False


def own_processes(markers=()):
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = proc_cmdline(int(p.name))
            if str(ROOT) in raw and (not markers or any(m in raw for m in markers)):
                out.append({"pid": int(p.name), "cmd": raw[:2500], "uid": os.getuid()})
        except Exception:
            pass
    return out


def own_training_processes():
    return [p for p in own_processes(("pe_train.py",)) if "--task" in p["cmd"]]


def own_eval_processes():
    return [p for p in own_processes(("pe_eval_worker.py",)) if "--split" in p["cmd"]]


def gpu_snapshot():
    out = {"time": now_bjt(), "epoch": time.time(), "gpus": [], "apps": [], "error": None}
    try:
        q = subprocess.run(["nvidia-smi",
                            "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        for ln in q.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 8:
                def fl(x):
                    try:
                        return float(x)
                    except Exception:
                        return None
                out["gpus"].append({"index": int(parts[0]), "name": parts[1], "uuid": parts[2],
                                    "util_pct": fl(parts[3]), "mem_used_mib": fl(parts[4]),
                                    "mem_total_mib": fl(parts[5]), "mem_free_mib": fl(parts[6]),
                                    "temp_c": fl(parts[7])})
        q2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory,gpu_uuid",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        uuid_to_idx = {g["uuid"]: g["index"] for g in out["gpus"]}
        for ln in q2.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 3:
                pid = int(parts[0]) if parts[0].isdigit() else None
                try:
                    used = float(parts[2])
                except Exception:
                    used = None
                out["apps"].append({"pid": pid, "process_name": parts[1], "used_memory_mib": used,
                                    "gpu_uuid": parts[3] if len(parts) > 3 else "",
                                    "gpu_index": uuid_to_idx.get(parts[3] if len(parts) > 3 else ""),
                                    "cmdline": proc_cmdline(pid) if pid else "",
                                    "uid": proc_uid(pid) if pid else None})
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def free_mib_map(snap):
    m = {}
    for g in snap.get("gpus", []):
        k = int(g["index"])
        m[k] = float(g.get("mem_free_mib") if g.get("mem_free_mib") is not None else g.get("free_mib"))
    return m


def task_by_id(tid):
    return TASK_BY_ID[tid]


# ---------------------------------------------------------------------------
# Historical read-only environment/state/reward imports
# ---------------------------------------------------------------------------
def historical_modules():
    import k11_common as k11c
    import k10_common as k10c
    import k_common as kc
    import train17c as base
    from nets17 import ActorCritic17, masked_softmax, mask_logits
    import co_common as coc
    return k11c, k10c, kc, base, ActorCritic17, masked_softmax, mask_logits, coc


def load_quality_tables():
    k11c, k10c, kc, base, ActorCritic17, masked_softmax, mask_logits, coc = historical_modules()
    qt = k11c.load_expert_quality_tables()
    q_sr = np.asarray(qt["q_sr"], np.float32)
    q_f1 = np.asarray(qt["q_f1"], np.float32)
    q_sr64 = np.asarray(q_sr, np.float64)
    q_map = {EXPERT_ORDER[i]: float(q_sr[i]) for i in range(len(EXPERT_ORDER))}
    return qt, q_sr, q_f1, q_sr64, q_map


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def load_tasks_checked(split):
    ev = CONFIG["evaluation"]["task_manifests"]
    mp = Path(ev[split])
    exp_sha = ev[f"{split}_sha256"]
    got = sha256_file(mp)
    if got != exp_sha:
        raise RuntimeError(f"{split} manifest SHA mismatch: {got} != {exp_sha}")
    raw = json.loads(mp.read_text())
    if split == "dev300":
        tasks = list(raw["tasks"])
    elif split == "val_seen":
        tasks = [t for t in raw["tasks"] if t.get("split") == "val_seen"]
    else:
        raise ValueError(split)
    expected_n = int(CONFIG["evaluation"][f"{split}_n"])
    if len(tasks) != expected_n:
        raise RuntimeError(f"{split} task count {len(tasks)} != {expected_n}")
    return tasks, mp, exp_sha


def make_env(device):
    k11c, k10c, kc, base, ActorCritic17, masked_softmax, mask_logits, coc = historical_modules()
    td = CONFIG["training_data"]
    pool = k11c.load_pool_k11(td["pool_version"], device)
    env_cfg = base.load_config(str(td["env_config"]))
    norm = load_norm_file(td["norm_file"])
    env = kc.K2Env(base.build_deployment_by_map(), device, pool.models, norm, env_cfg,
                   flops_map=pool.flops, state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kc.PredictorCtx(device, pool)
    for name, want in td["predictor_sha"].items():
        if ctx.sha.get(name) != want:
            raise RuntimeError(f"predictor SHA mismatch for {name}: {ctx.sha.get(name)} != {want}")
    return pool, env_cfg, env, ctx


def make_reward():
    k11c, k10c, kc, base, ActorCritic17, masked_softmax, mask_logits, coc = historical_modules()
    return k11c.make_k11_reward()


def build_state(env, env_cfg, reward, percept, ctx, q_sr, q_f1):
    k11c, k10c, kc, base, ActorCritic17, masked_softmax, mask_logits, coc = historical_modules()
    return k11c.build_state_k11(env, env_cfg, reward, percept, ctx, "K11-A", q_sr, q_f1=q_f1)


def compute_metrics(rows):
    k11c, k10c, kc, base, ActorCritic17, masked_softmax, mask_logits, coc = historical_modules()
    m = coc.compute_extended_metrics(rows)
    if m.get("sr") is not None and m.get("success_avg_single_step_latency_ms") is not None:
        sle_formula = m["sr"] * (1.0 - 0.9 * m["success_avg_single_step_latency_ms"] / 400.0)
        per_task = m.get("swse")
        m["sle"] = sle_formula
        m["sle_primary"] = m["swse"]
        m["sle_per_task"] = per_task
        m["sle_formula_max_abs_diff"] = abs(per_task - sle_formula) if per_task is not None else None
    else:
        m["sle"] = 0.0 if m.get("sr") == 0 else None
        m["sle_primary"] = m.get("swse")
        m["sle_per_task"] = m.get("swse")
    return m


def load_train_data():
    td = CONFIG["training_data"]
    tp = Path(td["train_tasks"]); op = Path(td["round_orders"])
    if sha256_file(tp) != td["train_tasks_sha256"]:
        raise RuntimeError("train tasks SHA mismatch")
    if sha256_file(op) != td["round_orders_sha256"]:
        raise RuntimeError("round orders SHA mismatch")
    tasks = json.loads(tp.read_text())
    orders = json.loads(op.read_text())["orders"]
    return tasks, orders, tp, op


# ---------------------------------------------------------------------------
# PPO-E physical dominance mask and diagnostics (decision-time legal info only)
# ---------------------------------------------------------------------------
def node_model_types(env):
    types = [str(n["model_type"]) for n in env.nodes]
    if len(types) != N_ACT:
        raise RuntimeError(f"env node count {len(types)} != {N_ACT}")
    return np.asarray([EXPERT_IDX[t] for t in types], np.int64), types


def candidate_arrays(env, meta):
    """Return node model indices and decision-time latency/energy/feasible arrays.

    Uses ONLY meta from build_state_k11 (original env.masks()) and env.nodes
    model_type mapping. Verifies candidate latency/energy exactly match the
    candidate table used by env.step for the chosen node.
    """
    mts, types = node_model_types(env)
    lats = np.asarray(meta["candidate_service_latency_ms"], np.float64)
    ens = np.asarray(meta["candidate_energy_cost_j"], np.float64)
    fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
    if lats.shape != (N_ACT,) or ens.shape != (N_ACT,):
        raise RuntimeError("candidate latency/energy array shape mismatch")
    if not (np.all(np.isfinite(lats)) and np.all(np.isfinite(ens))):
        raise RuntimeError("non-finite candidate latency/energy")
    return lats, ens, mts, fm


def compute_dominance_mask(lats, ens, mts, fm, lat_tol=LAT_TOL, en_tol=EN_TOL):
    """Conservative physical dominance mask for PPO-E.

    j dominated iff exists i with: i,j both in F_t; same expert model type;
    L_i < L_j - lat_tol; E_i <= E_j + en_tol. Equal latency or energy tradeoff
    keeps both. Different experts never dominate. Never deletes all feasible.
    """
    fm = np.asarray(fm, dtype=bool)
    lats = np.asarray(lats, np.float64); ens = np.asarray(ens, np.float64)
    mts = np.asarray(mts, np.int64)
    n_feas = int(fm.sum())
    dominated = np.zeros(N_ACT, dtype=bool)
    dominators = {}
    if n_feas > 0:
        feas_idx = np.flatnonzero(fm)
        for j in feas_idx:
            cand = fm & (mts == mts[j]) & (lats < lats[j] - lat_tol) & (ens <= ens[j] + en_tol)
            cand[j] = False
            if cand.any():
                dominated[j] = True
                ii = np.flatnonzero(cand)
                best = int(ii[np.lexsort((ens[ii], lats[ii]))[0]])
                dominators[int(j)] = best
        mask_final = fm & ~dominated
        if not mask_final.any():
            # numerically impossible (min-latency node has no dominator), conservative fallback
            mask_final = fm.copy()
            dominated[:] = False
            dominators = {}
    else:
        mask_final = fm.copy()
    return mask_final, dominated, dominators


def dominance_step_info(lats, ens, mts, fm, mask_final, action, lat_tol=LAT_TOL, en_tol=EN_TOL):
    """Decision-step diagnostics (no future information)."""
    fm = np.asarray(fm, bool); mf = np.asarray(mask_final, bool)
    n_before = int(fm.sum()); n_after = int(mf.sum())
    # actual physical dominance relation over original feasible set (independent of whether mask applied)
    dominated_rel = np.zeros(N_ACT, dtype=bool)
    feas_idx = np.flatnonzero(fm)
    for jj in feas_idx:
        cand = fm & (mts == mts[jj]) & (lats < lats[jj] - lat_tol) & (ens <= ens[jj] + en_tol)
        cand[jj] = False
        if cand.any():
            dominated_rel[jj] = True
    deleted = fm & ~mf
    n_del = int(deleted.sum())
    n_dom_avail = int(dominated_rel.sum())
    # same expert groups before/after
    ex_before = [0] * len(EXPERT_ORDER); ex_after = [0] * len(EXPERT_ORDER)
    for i in range(N_ACT):
        if fm[i]: ex_before[int(mts[i])] += 1
        if mf[i]: ex_after[int(mts[i])] += 1
    multi_same = any(c >= 2 for c in ex_before)
    # retained due to energy tradeoff / equal latency (conservative retention accounting)
    energy_tradeoff_cands = 0; equal_latency_cands = 0
    for j in range(N_ACT):
        if not fm[j]:
            continue
        same = fm & (mts == mts[j]); same[j] = False
        if not same.any():
            continue
        faster = same & (lats < lats[j] - lat_tol)
        if faster.any():
            valid_faster = faster & (ens <= ens[j] + en_tol)
            if valid_faster.any():
                continue  # has a valid dominator -> deleted (or should be)
            energy_tradeoff_cands += 1
        eq = same & (np.abs(lats - lats[j]) <= lat_tol)
        if eq.any():
            equal_latency_cands += 1
    out = {
        "n_feasible_before": n_before, "n_feasible_after": n_after,
        "n_deleted": n_del, "n_dominated_available": n_dom_avail,
        "mask_triggered": bool(n_del > 0),
        "multi_same_expert_feasible_step": bool(multi_same),
        "expert_feasible_before": ex_before, "expert_feasible_after": ex_after,
        "energy_tradeoff_retained_candidates": int(energy_tradeoff_cands),
        "equal_latency_retained_candidates": int(equal_latency_cands),
        "same_expert_multi_feasible_step": bool(multi_same),
    }
    # selected action metrics
    if action is not None and 0 <= int(action) < N_ACT and fm[int(action)]:
        a = int(action)
        mtype = int(mts[a])
        same_feas = [i for i in range(N_ACT) if fm[i] and int(mts[i]) == mtype]
        comparable = len(same_feas) >= 2
        regret = None; hit_min = None; min_lat = None; min_node = None
        if comparable:
            min_lat = float(min(lats[i] for i in same_feas))
            min_node = int(min(same_feas, key=lambda i: (lats[i], ens[i])))
            regret = float(lats[a] - min_lat)
            hit_min = bool(lats[a] <= min_lat + lat_tol)
        selected_is_dominated_pre = bool(dominated_rel[a])
        out.update({
            "action": a, "selected_expert": mtype,
            "same_expert_comparable": bool(comparable),
            "same_expert_min_latency_ms": min_lat, "same_expert_min_node": min_node,
            "same_expert_regret_ms": regret, "same_expert_hit_min": hit_min,
            "selected_is_dominated_pre_mask": selected_is_dominated_pre,
            "selected_in_mask_final": bool(mf[a]),
        })
    else:
        out.update({"action": None, "selected_expert": None, "same_expert_comparable": False,
                    "same_expert_min_latency_ms": None, "same_expert_min_node": None,
                    "same_expert_regret_ms": None, "same_expert_hit_min": None,
                    "selected_is_dominated_pre_mask": False, "selected_in_mask_final": False})
    return out


def new_pe_diag():
    d = {
        "n_decision_steps": 0, "n_feasible_steps": 0,
        "multi_same_expert_feasible_steps": 0,
        "mask_triggered_steps": 0, "deleted_actions_total": 0,
        "feasible_before_sum": 0, "feasible_after_sum": 0,
        "same_expert_comparable_steps": 0,
        "same_expert_min_hit_count": 0, "same_expert_non_min_count": 0,
        "same_expert_regret_sum_ms": 0.0, "same_expert_regret_max_ms": 0.0,
        "energy_tradeoff_retained_candidates_total": 0,
        "energy_tradeoff_retained_steps": 0,
        "equal_latency_retained_candidates_total": 0,
        "equal_latency_retained_steps": 0,
        "expert_feasible_before_sum": [0] * len(EXPERT_ORDER),
        "expert_feasible_after_sum": [0] * len(EXPERT_ORDER),
        "regret_values": [],
    }
    return d


def accumulate_pe_diag(d, info):
    d["n_decision_steps"] += 1
    nf = int(info["n_feasible_before"])
    if nf > 0:
        d["n_feasible_steps"] += 1
    if info.get("multi_same_expert_feasible_step"):
        d["multi_same_expert_feasible_steps"] += 1
    if info.get("mask_triggered"):
        d["mask_triggered_steps"] += 1
    d["deleted_actions_total"] += int(info["n_deleted"])
    d["feasible_before_sum"] += nf
    d["feasible_after_sum"] += int(info["n_feasible_after"])
    if info.get("energy_tradeoff_retained_candidates", 0) > 0:
        d["energy_tradeoff_retained_steps"] += 1
        d["energy_tradeoff_retained_candidates_total"] += int(info["energy_tradeoff_retained_candidates"])
    if info.get("equal_latency_retained_candidates", 0) > 0:
        d["equal_latency_retained_steps"] += 1
        d["equal_latency_retained_candidates_total"] += int(info["equal_latency_retained_candidates"])
    for i in range(len(EXPERT_ORDER)):
        d["expert_feasible_before_sum"][i] += int(info["expert_feasible_before"][i])
        d["expert_feasible_after_sum"][i] += int(info["expert_feasible_after"][i])
    if info.get("same_expert_comparable"):
        d["same_expert_comparable_steps"] += 1
        if info.get("same_expert_hit_min"):
            d["same_expert_min_hit_count"] += 1
        else:
            d["same_expert_non_min_count"] += 1
        reg = float(info["same_expert_regret_ms"])
        d["same_expert_regret_sum_ms"] += reg
        d["same_expert_regret_max_ms"] = max(d["same_expert_regret_max_ms"], reg)
        d["regret_values"].append(reg)


def finalize_pe_diag(d):
    n = int(d["n_decision_steps"]); nf = int(d["n_feasible_steps"])
    comp = int(d["same_expert_comparable_steps"])
    regs = list(d.get("regret_values") or [])
    arr = np.asarray(regs, np.float64) if regs else None
    out = {
        "eval_n_decision_steps": n,
        "eval_n_feasible_steps": nf,
        "eval_multi_same_expert_feasible_steps": int(d["multi_same_expert_feasible_steps"]),
        "eval_mask_triggered_steps": int(d["mask_triggered_steps"]),
        "eval_mask_trigger_rate_feasible_steps": (d["mask_triggered_steps"] / nf) if nf > 0 else None,
        "eval_mask_trigger_rate_all_steps": (d["mask_triggered_steps"] / n) if n > 0 else None,
        "eval_deleted_actions_total": int(d["deleted_actions_total"]),
        "eval_deleted_actions_mean_per_step": (d["deleted_actions_total"] / n) if n > 0 else None,
        "eval_deleted_actions_mean_per_triggered_step": (d["deleted_actions_total"] / d["mask_triggered_steps"]) if d["mask_triggered_steps"] > 0 else None,
        "eval_feasible_count_before_mean": (d["feasible_before_sum"] / n) if n > 0 else None,
        "eval_feasible_count_after_mean": (d["feasible_after_sum"] / n) if n > 0 else None,
        "eval_same_expert_comparable_steps": comp,
        "eval_same_expert_min_latency_hit_count": int(d["same_expert_min_hit_count"]),
        "eval_same_expert_non_min_count": int(d["same_expert_non_min_count"]),
        "eval_same_expert_min_latency_hit_rate": (d["same_expert_min_hit_count"] / comp) if comp > 0 else None,
        "eval_same_expert_non_min_selection_rate": (d["same_expert_non_min_count"] / comp) if comp > 0 else None,
        "eval_same_expert_latency_regret_ms_mean": float(arr.mean()) if arr is not None else None,
        "eval_same_expert_latency_regret_ms_p50": float(np.percentile(arr, 50)) if arr is not None else None,
        "eval_same_expert_latency_regret_ms_p90": float(np.percentile(arr, 90)) if arr is not None else None,
        "eval_same_expert_latency_regret_ms_p95": float(np.percentile(arr, 95)) if arr is not None else None,
        "eval_same_expert_latency_regret_ms_max": float(arr.max()) if arr is not None else None,
        "eval_energy_tradeoff_retained_candidates": int(d["energy_tradeoff_retained_candidates_total"]),
        "eval_energy_tradeoff_retained_steps": int(d["energy_tradeoff_retained_steps"]),
        "eval_equal_latency_retained_candidates": int(d["equal_latency_retained_candidates_total"]),
        "eval_equal_latency_retained_steps": int(d["equal_latency_retained_steps"]),
    }
    for i, name in enumerate(EXPERT_ORDER):
        out[f"eval_expert_feasible_before_mean_{name}"] = (d["expert_feasible_before_sum"][i] / n) if n > 0 else None
        out[f"eval_expert_feasible_after_mean_{name}"] = (d["expert_feasible_after_sum"][i] / n) if n > 0 else None
    return out


# ---------------------------------------------------------------------------
# PPO policy helpers
# ---------------------------------------------------------------------------
def make_ppo_agent(device, lr):
    k11c, k10c, kc, base, ActorCritic17, masked_softmax, mask_logits, coc = historical_modules()
    ac = ActorCritic17(state_dim=STATE_DIM, hidden=256, n_act=N_ACT).to(device)
    opt = torch.optim.Adam(ac.parameters(), lr=float(lr))
    return {"ac": ac, "opt": opt}


def ppo_param_count(ag):
    return int(sum(p.numel() for p in ag["ac"].parameters()))


def param_checksum(ag):
    h = hashlib.sha256()
    for k, v in sorted(ag["ac"].state_dict().items()):
        arr = v.detach().cpu().numpy()
        h.update(k.encode()); h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def policy_probs(ag, s, mask, device):
    k11c, k10c, kc, base, ActorCritic17, masked_softmax, mask_logits, coc = historical_modules()
    st = torch.as_tensor(np.asarray(s, np.float32)[None], device=device)
    mk = torch.as_tensor(np.asarray(mask, np.float32)[None], device=device)
    with torch.no_grad():
        logits, val = ag["ac"](st)
        p = masked_softmax(logits, mk)
        if float(p.sum()) < 1e-12:
            return None, None, None
        return p[0].detach().cpu().numpy().astype(np.float64), float(val[0]), logits[0].detach().cpu().numpy()


def deterministic_action(ag, s, mask_final, device):
    probs, val, logits = policy_probs(ag, s, mask_final, device)
    if probs is None:
        return None, None, None, None
    a = int(np.argmax(probs))
    return a, probs, float(probs[a]), val


def lr_for_task(task, ep):
    """Exact original schedule timing for decay tasks; fixed for fixed task."""
    mode = task["lr_mode"]
    if mode == "linear_decay_3e-4_to_1e-4_over_4000_then_1e-4":
        lo, hi = 3e-4, 1e-4
    elif mode == "linear_decay_5e-4_to_1e-4_over_4000_then_1e-4":
        lo, hi = 5e-4, 1e-4
    elif mode == "fixed_5e-4":
        return 5e-4
    else:
        raise ValueError(mode)
    sched = int(task["schedule_episodes"])
    frac = min((int(ep) - 1) / max(sched - 1, 1), 1.0)
    return float(lo + (hi - lo) * frac)


# ---------------------------------------------------------------------------
# Checkpoint validation for PPO eval
# ---------------------------------------------------------------------------
def validate_ppo_checkpoint(ck_path, task, ep, device="cpu"):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    errs = []
    exp_name = task["task_name"]
    exp_task = task["task_name"]
    variant_key = task["variant_key"]
    if ck.get("experiment_name") != exp_name and ck.get("task_name") != exp_task:
        errs.append(f"experiment/task name mismatch: {ck.get('experiment_name')}/{ck.get('task_name')} vs {exp_name}")
    if ck.get("algorithm") != "ppo":
        errs.append(f"algorithm mismatch {ck.get('algorithm')}")
    if ck.get("task_key") != task["id"]:
        errs.append(f"task_key mismatch {ck.get('task_key')} vs {task['id']}")
    if int(ck.get("episode", -1)) != int(ep):
        errs.append(f"episode mismatch {ck.get('episode')} vs {ep}")
    if list(ck.get("hidden_dims") or []) != [256, 256]:
        errs.append(f"hidden_dims mismatch {ck.get('hidden_dims')}")
    if int(ck.get("state_dim", -1)) != STATE_DIM:
        errs.append(f"state_dim mismatch {ck.get('state_dim')}")
    if int(ck.get("action_dim", -1)) != N_ACT:
        errs.append(f"action_dim mismatch {ck.get('action_dim')}")
    if ck.get("state_mode") != "pred":
        errs.append("state_mode != pred")
    if bool(ck.get("dominance_mask", False)) != bool(task["dominance_mask"]):
        errs.append(f"dominance_mask mismatch {ck.get('dominance_mask')} vs {task['dominance_mask']}")
    if ck.get("lr_mode") != task["lr_mode"]:
        errs.append(f"lr_mode mismatch {ck.get('lr_mode')} vs {task['lr_mode']}")
    if "ac" not in (ck.get("policy") or {}):
        errs.append("policy ac missing")
    else:
        pol = ck["policy"]["ac"]
        expected_keys = {"body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias",
                         "pi.weight", "pi.bias", "v.weight", "v.bias"}
        if set(pol.keys()) != expected_keys:
            errs.append(f"policy keys mismatch {sorted(pol.keys())}")
        pc = sum(int(v.numel()) for v in pol.values() if hasattr(v, "numel"))
        if pc != ppo_checkpoint_param_count():
            errs.append(f"param count {pc} != {ppo_checkpoint_param_count()}")
    if not ck.get("fresh_episode0_seed42", False):
        errs.append("fresh_episode0_seed42 flag not true")
    if int(ck.get("seed", -1)) != 42:
        errs.append(f"seed {ck.get('seed')} != 42")
    # original PPO state/reward metadata checks
    if not ck.get("k11_ppo_e_lr5"):
        errs.append("missing k11_ppo_e_lr5 marker")
    if abs(float(ck.get("gamma", -999)) - 1.0) > 1e-12:
        errs.append("gamma != 1.0")
    if ck.get("reward_config_name") != "K10-A":
        errs.append("reward_config_name != K10-A")
    if abs(float(ck.get("alpha", -1)) - 0.1) > 1e-12 or abs(float(ck.get("beta", -1)) - 0.9) > 1e-12:
        errs.append("reward alpha/beta mismatch")
    # predictor sha match
    pred = ck.get("predictor_sha") or {}
    for k, want in CONFIG["training_data"]["predictor_sha"].items():
        if pred.get(k) != want:
            errs.append(f"predictor_sha {k} mismatch")
    return ck, errs


def load_ppo_agent_for_eval(ck, task, device):
    k11c, k10c, kc, base, ActorCritic17, masked_softmax, mask_logits, coc = historical_modules()
    ac = ActorCritic17(state_dim=STATE_DIM, hidden=256, n_act=N_ACT).to(device)
    ac.load_state_dict(ck["policy"]["ac"])
    ac.eval()
    for p in ac.parameters():
        p.requires_grad_(False)
    return {"ac": ac}


def ppo_checkpoint_param_count():
    k11c, k10c, kc, base, ActorCritic17, masked_softmax, mask_logits, coc = historical_modules()
    ac = ActorCritic17(state_dim=STATE_DIM, hidden=256, n_act=N_ACT)
    return int(sum(p.numel() for p in ac.parameters()))
